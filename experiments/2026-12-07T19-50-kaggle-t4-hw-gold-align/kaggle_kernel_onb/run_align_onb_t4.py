#!/usr/bin/env python3
"""Kaggle 2xT4 FP16-only Symbolic GOLD Aligner — ONB musman (onb_gold1, 2 shards across GPU0 + GPU1)."""
import os, sys, json, glob, tarfile, pathlib, subprocess, time
from collections import defaultdict

WORK = pathlib.Path("/tmp/work_gold_onb")
WORK.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(WORK / "hf_cache")
os.environ["TMPDIR"] = str(WORK / "tmp")
(WORK / "tmp").mkdir(parents=True, exist_ok=True)

HF_REPO = "gregoreesmaa/sheet-music-converter-omr"
HF_CKPT = "checkpoints/iter27_s2/milestones/step_006000_ema.pt"
HF_OUT_PREFIX = "datasets/iter28/hw_gold_align_onb_t4"

def run(cmd, cwd=None, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)

def read_hf_token():
    for pat in ["/kaggle/input/**/hf_token.txt", "/kaggle/input/**/token.txt"]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            tok = pathlib.Path(hits[0]).read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return os.environ.get("HF_TOKEN", "").strip()

def main():
    t0 = time.time()
    tok = read_hf_token()
    assert tok, "HF token not found in /kaggle/input/omr-hf-auth!"
    os.environ["HF_TOKEN"] = tok

    # 1. Deps
    run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "verovio", "music21"])
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=tok)

    # 2. Clone repos & build assembly-serialize release binary
    repo_dir = WORK / "sheet-music-converter"
    mscz_dir = WORK / "mscz-rs"
    if not repo_dir.exists():
        run(["git", "clone", "--depth", "1", "-b", "master", "https://github.com/gregoreesmaa/sheet-music-converter.git", str(repo_dir)])
    if not mscz_dir.exists():
        run(["git", "clone", "--depth", "1", "-b", "main", "https://github.com/gregoreesmaa/mscz-rs.git", str(mscz_dir)])
    if subprocess.run(["which", "cargo"], capture_output=True).returncode != 0:
        run(["bash", "-lc", "curl https://sh.rustup.rs -sSf | sh -s -- -y --default-toolchain stable"])
    env_cargo = dict(os.environ)
    env_cargo["PATH"] = f"{os.path.expanduser('~/.cargo/bin')}:{env_cargo.get('PATH', '')}"
    run(["cargo", "build", "--release"], cwd=str(repo_dir / "converter" / "assembly-serialize"), env=env_cargo)
    aser_bin = repo_dir / "converter" / "assembly-serialize" / "target" / "release" / "assembly-serialize"
    assert aser_bin.is_file(), f"Missing {aser_bin}"

    # 3. Download checkpoint + 2 ONB shards from HF
    ckpt_p = hf_hub_download(HF_REPO, HF_CKPT, repo_type="dataset", local_dir=str(WORK / "ckpt"), token=tok)
    shard_jobs = []
    orig_img_map = {}
    for s_idx in (0, 1):
        tar_p = hf_hub_download(HF_REPO, f"staging/hw_gold_align_shards/onb_gold1_shard{s_idx}.tar", repo_type="dataset", local_dir=str(WORK / "shards"), token=tok)
        s_dir = WORK / f"shard_{s_idx}"
        s_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(s_dir)
        os.remove(tar_p)
        abs_jobs_p = s_dir / "jobs_abs.jsonl"
        with open(s_dir / "jobs_rel.jsonl", encoding="utf-8") as fin, open(abs_jobs_p, "w", encoding="utf-8") as fout:
            for ln in fin:
                if not ln.strip(): continue
                r = json.loads(ln)
                r["image"] = str(s_dir / r["image"])
                orig_img_map[r["stem"]] = r.get("orig_image", r["image"])
                for c in r.get("candidates", []):
                    if c.get("xml_path"):
                        c["xml_path"] = str(s_dir / c["xml_path"])
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        shard_jobs.append(abs_jobs_p)

    # 4. Launch GPU 0 + GPU 1 in parallel (STRICT Turing T4 --dtype fp16!)
    procs = []
    out_files = []
    for g_idx, jp in enumerate(shard_jobs):
        g_out = WORK / f"out_gpu{g_idx}" / "gold_pages.jsonl"
        g_out.parent.mkdir(parents=True, exist_ok=True)
        out_files.append(g_out)
        g_env = dict(os.environ)
        g_env["CUDA_VISIBLE_DEVICES"] = str(g_idx)
        cmd = [
            sys.executable, "-u",
            str(repo_dir / "scripts" / "align_cached_hw_symbolic.py"),
            "--checkpoint", ckpt_p,
            "--jobs-jsonl", str(jp),
            "--out-jsonl", str(g_out),
            "--dtype", "fp16",
            "--tf-refine",
            "--use-mtp-spec",
            "--max-pages", "5000",
        ]
        print(f"Launching GPU {g_idx}:", " ".join(cmd), flush=True)
        procs.append(subprocess.Popen(cmd, cwd=str(repo_dir), env=g_env))

    rcs = [p.wait() for p in procs]
    print("GPU worker exit codes:", rcs, flush=True)

    # 5. Merge promoted rows + tar bekerns + upload to HF
    merged_rows = []
    bek_files = []
    for g_idx, g_out in enumerate(out_files):
        if g_out.is_file():
            for ln in g_out.read_text(encoding="utf-8").splitlines():
                if not ln.strip(): continue
                r = json.loads(ln)
                stem = r.get("stem", "")
                if stem in orig_img_map:
                    r["orig_image"] = orig_img_map[stem]
                for bp in r.get("bekerns", []):
                    if os.path.isfile(bp):
                        bek_files.append(bp)
                r["bekern_basenames"] = [os.path.basename(bp) for bp in r.get("bekerns", [])]
                merged_rows.append(r)

    merged_p = WORK / "gold_pages_onb_t4.jsonl"
    with open(merged_p, "w", encoding="utf-8") as fout:
        for r in merged_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    bek_tar = WORK / "bekerns_onb_t4.tar.gz"
    with tarfile.open(bek_tar, "w:gz") as tf:
        seen = set()
        for bp in bek_files:
            bn = os.path.basename(bp)
            if bn not in seen:
                tf.add(bp, arcname=bn)
                seen.add(bn)

    summary = {
        "pool": "onb_gold1",
        "teacher_ckpt": HF_CKPT,
        "dtype": "fp16",
        "tf_refine": True,
        "gpu_rcs": rcs,
        "n_promoted": len(merged_rows),
        "n_bekern_files": len(bek_files),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    sum_p = WORK / "summary_onb_t4.json"
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps(summary), flush=True)

    for lp, fn in [(merged_p, "gold_pages_onb_t4.jsonl"), (bek_tar, "bekerns_onb_t4.tar.gz"), (sum_p, "summary_onb_t4.json")]:
        api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"{HF_OUT_PREFIX}/{fn}", repo_id=HF_REPO, repo_type="dataset")
        print(f"UPLOADED {HF_OUT_PREFIX}/{fn}", flush=True)

if __name__ == "__main__":
    main()
