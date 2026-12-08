param(
    [string]$sess = "iter29-slot1",
    [string]$InitHfPath = "checkpoints/iter27_s2/milestones/step_006000_ema.pt",
    [string]$ManifestHfPath = "datasets/iter29_delta_shards/uni_fullpage_iter29_colab.jsonl",
    [string]$Tag = "iter29_s2",
    [switch]$ReuseExistingSession,
    [switch]$KeepSession,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location C:\Users\grego\projects\sheet-music-converter

# Zero bytes on C: (all caches and temp on D:)
$env:HF_HOME = "D:\tmp\rerender_full\cache\hf_home"
$env:HF_HUB_CACHE = "D:\tmp\rerender_full\cache\hf_home\hub"
$env:HF_XET_CACHE = "D:\tmp\rerender_full\cache\hf_home\xet"
$env:HF_XET_HIGH_PERFORMANCE = "1"
$env:HF_TOKEN_PATH = "$env:USERPROFILE\.cache\huggingface\token"
$env:TEMP = "D:\tmp\rerender_full\tmp"
$env:TMP = "D:\tmp\rerender_full\tmp"

$specDir = "D:\tmp\colab-iter29"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
$dryRunFlag = if ($DryRun) { "1" } else { "0" }
Write-Output "[$sess] Staging Iter 29 SFT (tag=$Tag, Pure SFT + WSD Cooldown, v13_iter29, 4k steps, pinned KL-Lock anchor, Init=$InitHfPath, Reuse=$ReuseExistingSession, KeepSession=$KeepSession, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
init_hf_path = sys.argv[2]
manifest_hf_path = sys.argv[3]
tag = sys.argv[4]
git_commit = sys.argv[5]
dry_run = (sys.argv[6] == "1") if len(sys.argv) > 6 else False

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

iter25_tars = [f for f in all_files if f.startswith("datasets/iter25_shards/shards/") and f.endswith(".tar")]
iter26_delta_tars = [f for f in all_files if f.startswith("datasets/iter26_delta_shards/shards/") and f.endswith(".tar")]
iter27_delta_tars = [f for f in all_files if f.startswith("datasets/iter27_delta_shards/shards/") and f.endswith(".tar")]
iter28_delta_tars = [f for f in all_files if f.startswith("datasets/iter28_delta_shards/shards/") and f.endswith(".tar")]
iter29_delta_tars = [f for f in all_files if f.startswith("datasets/iter29_delta_shards/shards/") and f.endswith(".tar")]

if not iter25_tars or not iter26_delta_tars or not iter27_delta_tars or not iter28_delta_tars:
    raise RuntimeError(
        f"Missing base shards on HF: iter25={len(iter25_tars)} iter26={len(iter26_delta_tars)} "
        f"iter27={len(iter27_delta_tars)} iter28={len(iter28_delta_tars)}"
    )

if not iter29_delta_tars or manifest_hf_path not in all_set:
    raise RuntimeError(f"Missing iter29_delta_shards on HF: tars={len(iter29_delta_tars)}, manifest={manifest_hf_path} present={manifest_hf_path in all_set}")

data_shards = [
    *[[t, "iter25"] for t in iter25_tars],
    *[[t, "iter26_delta"] for t in iter26_delta_tars],
    *[[t, "iter27_delta"] for t in iter27_delta_tars],
    *[[t, "iter28_delta"] for t in iter28_delta_tars],
    *[[t, "iter29_delta"] for t in iter29_delta_tars],
    ["datasets/exp_u02/real_substrates_bank_v1.tar", "exp_u02/substrates"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "rism_style_1500"],
]

check_paths = [init_hf_path, manifest_hf_path, *[s[0] for s in data_shards]]
missing = [p for p in check_paths if p not in all_set]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

overrides = [
    "stratified-preset=v13_iter29",
    "max-image-repeats=5",
    "real-substrate-prob=0.40",
    "muon-lr=7.5e-5",
    "lr=5.0e-5",
    "warmup-steps=200",
    "wsd-decay-frac=0.20",
    "min-lr-ratio=0.10",
    "pos2d-lr-scale=0.25",
    "logit-z-loss-weight=1e-4",
    "mtp-loss-weight=0.05",
    "mixstyle-prob=0.25",
    "tok-dropout=0.12",
    "dynamic-routing=true",
    "saliency-loss-weight=0.10",
    "pseudo-struct-rkl-weight=0.25",
    "pseudo-struct-rkl-temp=1.0",
    "text-aux-loss-weight=0.75",
    "state-token-loss-weight=2.5",
    "expr-token-loss-weight=1.5",
    "struct-token-loss-weight=3.0",
    "bd3-repair-weight=0.0",
    "stroke-hog-weight=0.0",
    "sys-y-loss-weight=0.25",
    "sys-count-loss-weight=0.25",
    "staff-seg-loss-weight=0.0",
    "use-sys-y-aux=true",
    "use-sys-count-aux=true",
    "use-staff-seg-aux=false",
    "no-use-staff-seg-aux=true",
    "label-smoothing=0.0",
    "cass-prob=0.0",
    "cass-batch-prob=0.0",
    "save-every-minutes=5.0",
    "torch-compile=false",
]

spec = {
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "recipe": "iter20",
    "stage": "stage2",
    "steps": 4000,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "data_shards": data_shards,
    "input_flags": {
        "--fullpage-manifest": "/content/data/iter26_delta/uni_fullpage_iter26_colab.jsonl",
        "--rism-style-dir": "/content/data/rism_style_1500",
        "--real-substrate-dir": "/content/data/exp_u02/substrates",
        "--pseudo-rkl-ref-ckpt": "/content/init_iter26.pt",
    },
    "overrides": overrides,
    "milestones": [1500, 2500, 4000],
    "git_commit": git_commit,
}

out_json = spec_dir / "run_spec_iter26.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(
    f"[iter29-stager] Wrote {out_json} (tag={tag}, v13_iter29, 4000 steps, "
    f"{len(iter25_tars)} iter25 + {len(iter26_delta_tars)} iter26 + {len(iter27_delta_tars)} iter27 + "
    f"{len(iter28_delta_tars)} iter28 + {len(iter29_delta_tars)} iter29 shards, init={init_hf_path})"
)
'@

$specGenPath = "$specDir\_gen_iter29_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $ManifestHfPath $Tag $gitCommit $dryRunFlag
if ($LASTEXITCODE -ne 0) { throw "Iter 29 spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT provisioned."
    exit 0
}

$ErrorActionPreference = "Continue"
if ($ReuseExistingSession) {
    Write-Output "[$sess] Hot-swapping live Colab VM '$sess' via restart-kernel (zero 503 wait!)..."
    & .\.venv\Scripts\colab.exe restart-kernel -s $sess
    if ($LASTEXITCODE -ne 0) { throw "colab restart-kernel -s $sess failed (rc=$LASTEXITCODE)" }
    Start-Sleep -Seconds 5
    $cleanPy = "$specDir\_clean_runs.py"
    [System.IO.File]::WriteAllText($cleanPy, "import shutil`nshutil.rmtree('/content/runs', ignore_errors=True)`nprint('Cleaned old /content/runs; kept /content/data and /content/init_iter26.pt intact; disk:', shutil.disk_usage('/content'))`n", (New-Object System.Text.UTF8Encoding($false)))
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 120 -f $cleanPy
} else {
    # Strictly H100 -> A100 ONLY (ZERO L4 fallback!)
    $env:COLAB_CLI_ASSIGN_RETRIES = "0"
    $created = $false
    for ($round = 1; $round -le 30; $round++) {
        foreach ($gpu in @("H100", "A100")) {
            Write-Output "[$sess] Round $round/30: Attempting Colab GPU=$gpu for $sess..."
            & .\.venv\Scripts\colab.exe new -s $sess --gpu $gpu
            if ($LASTEXITCODE -eq 0) {
                Write-Output "[$sess] Provisioned $gpu for $sess!"
                $created = $true
                break
            }
            Start-Sleep -Seconds 5
        }
        if ($created) { break }
        Write-Output "[$sess] Transient 503 on H100/A100; waiting 60s before retry..."
        Start-Sleep -Seconds 60
    }
    if (-not $created) {
        Write-Error "Failed to provision H100/A100 for $sess after 30 rounds"
        exit 1
    }
}

$remoteScript = "experiments\2026-12-05T16-00-iter26-s2\colab_remote_iter26.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_iter26.json" /content/run_spec_iter26.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_iter26.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching Iter 29 SFT (Pure SFT + WSD Cooldown, v13_iter29, 20-step perf gate + 4,000 steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_iter26.py exited with rc=$rc"
    exit $rc
} finally {
    if (-not $KeepSession) {
        & .\.venv\Scripts\colab.exe stop -s $sess
    } else {
        Write-Output "[$sess] -KeepSession set: keeping warm GPU '$sess' alive!"
    }
}
