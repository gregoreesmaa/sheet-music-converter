param(
    [string]$sess = "exp-z1-slot",
    [string]$InitHfPath = "checkpoints/iter25_s2/milestones/step_002000_ema.pt",
    [string]$Tag = "exp_z1_purece_keep_router",
    [int]$Steps = 2000,
    [switch]$ReuseExistingSession,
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

$specDir = "D:\tmp\colab-exp-z1"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-Z1 (De-Confounded Pure-CE + KEEP InkTokenRouterV2 dynamic_routing & saliency_loss + KEEP EXP-U05 KL-Lock 0.25, ${Steps} steps from $InitHfPath, H100/A100 ONLY, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
init_hf_path = sys.argv[2]
tag = sys.argv[3]
steps = int(sys.argv[4])
git_commit = sys.argv[5]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

manifest_hf_path = "datasets/iter25_shards/uni_fullpage_iter25_colab.jsonl"
iter25_tars = [f for f in all_files if f.startswith("datasets/iter25_shards/shards/") and f.endswith(".tar")]
if not iter25_tars:
    raise RuntimeError("No datasets/iter25_shards/shards/*.tar found on HF yet!")

data_shards = [
    *[[t, "iter25"] for t in iter25_tars],
    ["datasets/exp_u02/real_substrates_bank_v1.tar", "exp_u02/substrates"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "rism_style_1500"],
]

missing = [p for p in [init_hf_path, manifest_hf_path, *[s[0] for s in data_shards]] if p not in all_set]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

# De-confounded Pure-CE overrides:
#   KEEP: InkTokenRouterV2 dynamic_routing=True (max_keep_ratio=0.75), saliency_loss=0.10,
#         EXP-U05 KL-Lock (pseudo-struct-rkl-weight=0.25, temp=1.0), text-aux-loss-weight=0.25.
#   STRIP: bd3, stroke_hog, sys_y, sys_count, staff_seg, mtp, cass, label_smoothing, mixstyle,
#          and set state=expr=struct=1.0.
overrides = [
    "stratified-preset=v10_iter24",
    "max-image-repeats=7",
    "real-substrate-prob=0.40",
    "muon-lr=1.5e-4",
    "lr=1.0e-4",
    "warmup-steps=100",
    "wsd-decay-frac=0.15",
    "min-lr-ratio=0.05",
    "gpu-ema-decay=0.995",
    "gpu-ema-every=2",
    "tok-dropout=0.12",
    "dynamic-routing=true",
    "saliency-loss-weight=0.10",
    "pseudo-struct-rkl-weight=0.25",
    "pseudo-struct-rkl-temp=1.0",
    "text-aux-loss-weight=0.25",
    "state-token-loss-weight=1.0",
    "expr-token-loss-weight=1.0",
    "struct-token-loss-weight=1.0",
    "mtp-loss-weight=0.0",
    "bd3-repair-weight=0.0",
    "stroke-hog-weight=0.0",
    "sys-y-loss-weight=0.0",
    "sys-count-loss-weight=0.0",
    "staff-seg-loss-weight=0.0",
    "use-sys-y-aux=false",
    "no-use-sys-y-aux=true",
    "use-sys-count-aux=false",
    "no-use-sys-count-aux=true",
    "use-staff-seg-aux=false",
    "no-use-staff-seg-aux=true",
    "label-smoothing=0.0",
    "cass-prob=0.0",
    "cass-batch-prob=0.0",
    "mixstyle-prob=0.0",
    "torch-compile=false",
]

milestones = sorted({m for m in [1000, steps] if 0 < m <= steps})
spec = {
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "recipe": "iter20",
    "stage": "stage2",
    "steps": steps,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "data_shards": data_shards,
    "input_flags": {
        "--fullpage-manifest": "/content/data/iter25/uni_fullpage_iter25_colab.jsonl",
        "--rism-style-dir": "/content/data/rism_style_1500",
        "--real-substrate-dir": "/content/data/exp_u02/substrates",
    },
    "overrides": overrides,
    "milestones": milestones,
    "git_commit": git_commit,
}

out_json = spec_dir / "run_spec_exp_z1.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(
    f"[exp-z1-stager] Wrote {out_json} ({len(iter25_tars)} iter25 shards + EXP-U02 substrates + RISM style pool, "
    f"steps={steps}, milestones={milestones}, init={init_hf_path})"
)
'@

$specGenPath = "$specDir\_gen_exp_z1_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $Steps $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-Z1 spec generation failed (rc=$LASTEXITCODE)" }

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
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 120 -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['/content/runs', '/content/data/exp_l2b_labeled', '/content/data/exp_d8_shard04', '/content/data/exp_l2b_unlabeled']]; print('Cleaned old GRPO scratch; disk:', shutil.disk_usage('/content'))"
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

# Reuse spec-driven Colab runner (includes mandatory 20-step perf gate + HF 5-min sync/auto-resume)
$remoteScript = "experiments\2026-12-05T00-05-iter25-s2-v4-font10x\colab_remote_iter25.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_exp_z1.json" /content/run_spec_iter25.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_exp_z1.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-Z1 (mandatory 20-step perf gate + ${Steps} steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_iter25.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
