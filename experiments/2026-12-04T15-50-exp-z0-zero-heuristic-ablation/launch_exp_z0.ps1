param(
    [ValidateSet("B", "C")]
    [string]$Arm = "B",
    [string]$sess = "",
    [string]$InitHfPath = "checkpoints/iter23_s2/milestones/step_002000_ema.pt",
    [int]$StopAfterStep = 2000,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location C:\Users\grego\projects\sheet-music-converter

if ([string]::IsNullOrWhiteSpace($sess)) {
    $sess = if ($Arm -eq "B") { "exp-z0-arm-b-purece" } else { "exp-z0-arm-c-siglip2" }
}
$Tag = if ($Arm -eq "B") { "exp_z0_arm_b_purece" } else { "exp_z0_arm_c_siglip2" }

# Zero bytes on C: (all caches and temp on D:)
$env:HF_HOME = "D:\tmp\rerender_full\cache\hf_home"
$env:HF_HUB_CACHE = "D:\tmp\rerender_full\cache\hf_home\hub"
$env:HF_XET_CACHE = "D:\tmp\rerender_full\cache\hf_home\xet"
$env:HF_XET_HIGH_PERFORMANCE = "1"
$env:HF_TOKEN_PATH = "$env:USERPROFILE\.cache\huggingface\token"
$env:TEMP = "D:\tmp\rerender_full\tmp"
$env:TMP = "D:\tmp\rerender_full\tmp"

$specDir = "D:\tmp\colab-exp-z0-arm-$($Arm.ToLower())"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-Z0 Arm $Arm (gate @ step $StopAfterStep on 6k WSD, H100/A100 ONLY, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
arm = sys.argv[2]
init_hf_path = sys.argv[3]
tag = sys.argv[4]
stop_after_step = int(sys.argv[5])
git_commit = sys.argv[6]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

manifest_hf_path = "datasets/iter24/uni_fullpage_iter24_colab.jsonl"
iter24_tars = [f for f in all_files if f.startswith("datasets/iter24/shards/") and f.endswith(".tar")]
if not iter24_tars:
    raise RuntimeError("No datasets/iter24/shards/*.tar found on HF yet!")

data_shards = [
    *[[t, "iter24"] for t in iter24_tars],
    ["datasets/exp_u02/real_substrates_bank_v1.tar", "exp_u02/substrates"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "rism_style_1500"],
]

missing = [p for p in [init_hf_path, manifest_hf_path, *[s[0] for s in data_shards]] if p not in all_set]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

common_pure_ce = [
    "stratified-preset=v10_iter24",
    "max-image-repeats=7",
    "real-substrate-prob=0.40",
    "muon-lr=1.5e-4",
    "lr=1.0e-4",
    "warmup-steps=300",
    "wsd-decay-frac=0.30",
    "min-lr-ratio=0.05",
    "tok-dropout=0.12",
    "state-token-loss-weight=1.0",
    "expr-token-loss-weight=1.0",
    "struct-token-loss-weight=1.0",
    "mtp-loss-weight=0.0",
    "bd3-repair-weight=0.0",
    "stroke-hog-weight=0.0",
    "saliency-loss-weight=0.0",
    "sys-y-loss-weight=0.0",
    "sys-count-loss-weight=0.0",
    "staff-seg-loss-weight=0.0",
    "pseudo-struct-rkl-weight=0.0",
    "label-smoothing=0.0",
    "cass-prob=0.0",
    "cass-batch-prob=0.0",
    "mixstyle-prob=0.0",
    "use-sys-y-aux=false",
    "use-sys-count-aux=false",
    "gpu-ema-decay=0.99",
    "gpu-ema-every=1",
    "torch-compile=false",
]

if arm == "B":
    arm_overrides = [*common_pure_ce, "no-dynamic-routing=true"]
else:
    arm_overrides = [
        "vision-backbone=siglip2_naflex",
        "siglip2-model-id=google/siglip2-so400m-patch16-naflex",
        "siglip2-max-patches=1536",
        "aniso-patch-merger=false",
        "batch-size=2",
        "grad-accum=8",
        *common_pure_ce,
    ]

spec = {
    "arm": arm,
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "recipe": "iter20",
    "stage": "stage2",
    "steps": 6000,
    "stop_after_step": stop_after_step,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "data_shards": data_shards,
    "input_flags": {
        "--fullpage-manifest": "/content/data/iter24/uni_fullpage_iter24_colab.jsonl",
        "--rism-style-dir": "/content/data/rism_style_1500",
        "--real-substrate-dir": "/content/data/exp_u02/substrates",
    },
    "overrides": arm_overrides,
    "milestones": [2000],
    "git_commit": git_commit,
}

out_json = spec_dir / "run_spec_exp_z0.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-z0-stager] Wrote {out_json} (arm={arm}, {len(iter24_tars)} iter24 shards + EXP-U02 substrates, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_exp_z0_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $Arm $InitHfPath $Tag $StopAfterStep $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-Z0 Arm $Arm spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT provisioned."
    exit 0
}

# Strictly H100 -> A100 ONLY (ZERO L4 fallback!)
$env:COLAB_CLI_ASSIGN_RETRIES = "0"
$ErrorActionPreference = "Continue"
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

$remoteScript = "experiments\2026-12-04T15-50-exp-z0-zero-heuristic-ablation\colab_remote_exp_z0.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_exp_z0.json" /content/run_spec_exp_z0.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_exp_z0.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-Z0 Arm $Arm (20-step perf gate + gate @ step $StopAfterStep -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_exp_z0.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
