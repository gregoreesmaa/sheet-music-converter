param(
    [string]$sess = "exp-l6b-v24b-clean-controlled",
    [string]$InitHfPath = "checkpoints/iter25_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "exp_l6b_v24b_clean_controlled",
    [switch]$ConfirmConditionalTrigger,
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

# 1. Mandatory 0-CU 20-page CPU anti-hack pytest pre-gate
$preGateTest = "tmp-train\mvd\test_exp_l6b_v24b_antihack.py"
if (-not (Test-Path $preGateTest)) {
    throw "BLOCKED: Mandatory 20-page CPU anti-hack pre-gate test missing ($preGateTest). Implement v24b_clean 4-bug fix + anti-hack pytest before launching EXP-L6b."
}
Write-Output "[$sess] Running mandatory 20-page CPU anti-hack pre-gate ($preGateTest)..."
& .\.venv\Scripts\python.exe -m pytest -q $preGateTest
if ($LASTEXITCODE -ne 0) {
    throw "BLOCKED: Mandatory 20-page CPU anti-hack pre-gate FAILED (rc=$LASTEXITCODE). Spend 0 CU; fix v24b_clean before retrying."
}
Write-Output "[$sess] CPU anti-hack pre-gate PASSED (< 3 ms/sample, all 4 loopholes blocked)."

# 2. Conditional trigger safety lock (prevents premature GPU spend before EXP-L5b verdict)
if (-not $DryRun -and -not $ConfirmConditionalTrigger) {
    throw "CONDITIONAL HOLD: EXP-L6b is conditional on EXP-L5b finishing and v23 plateauing. Re-run with -ConfirmConditionalTrigger (or use -DryRun to stage spec only)."
}

$specDir = "D:\tmp\colab-exp-l6b"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-L6b (v24b_clean 4-bug-fixed Dr. GRPO, 0 drift vs EXP-L5, 400 steps, ~18 CU, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
init_hf_path = sys.argv[2]
tag = sys.argv[3]
git_commit = sys.argv[4]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

if init_hf_path not in all_files:
    raise RuntimeError(f"Warm-start checkpoint missing on HF: {init_hf_path}")

data_shards = [
    ["datasets/exp_l2b/exp_l2b_labeled_curriculum.tar", "exp_l2b_labeled"],
    ["datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar", "exp_d8_shard04"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "exp_l2b_unlabeled"],
]
exp_d8_manifest_hf = "datasets/iter20/exp_d8_hwsim_v01014_full/manifest_shard_04.jsonl"

missing_shards = [s[0] for s in data_shards if s[0] not in all_files]
if exp_d8_manifest_hf not in all_files:
    missing_shards.append(exp_d8_manifest_hf)
if missing_shards:
    raise RuntimeError(f"Missing required HF shards: {missing_shards}")

# Zero config drift vs EXP-L5: ONLY --verifier-version changes to v24b_clean and --max-steps locked to 400
spec = {
    "tag": tag,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "init_hf_path": init_hf_path,
    "data_shards": data_shards,
    "exp_d8_manifest_hf": exp_d8_manifest_hf,
    "seed": 42,
    "git_commit": git_commit,
    "train_args": [
        "--preset", "iter15_pro200m",
        "--bekern-full",
        "--aniso-patch-merger",
        "--max-mem-tokens", "6144",
        "--max-len", "1536",
        "--verifier-version", "v24b_clean",
        "--grad-accum", "2",
        "--dr-grpo",
        "--zero-var-skip",
        "--hw-curriculum",
        "--photo-aug-prob", "0.50",
        "--unlabeled-frac", "0.30",
        "--group-size", "4",
        "--temperature", "0.85",
        "--top-p", "0.95",
        "--clip-eps", "0.2",
        "--kl-beta", "0.05",
        "--lr", "4e-6",
        "--max-steps", "400",
        "--save-every", "200",
        "--log-every", "5",
        "--grad-checkpoint",
        "--bf16",
    ],
}

out_json = spec_dir / "run_spec_grpo_l2b.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-l6b-stager] Wrote {out_json} ({len(data_shards)} verified HF shards, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_grpo_l6b_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-L6b spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Pre-gate passed & spec staged in $specDir; Colab VM NOT provisioned."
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

$remoteScript = "experiments\2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled\colab_remote_grpo_l2b.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_grpo_l2b.json" /content/run_spec_grpo_l2b.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_grpo_l2b.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-L6b (v24b_clean 4-bug-fixed ga=2, 400 steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_grpo_l2b.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
