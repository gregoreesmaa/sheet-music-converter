<#
.SYNOPSIS
    Launches EXP-L6-DAPO (DAPO-Adaptive RLVR on iter25_s2 step_006000_ema.pt) on Google Colab H100 -> A100 ONLY.

.DESCRIPTION
    PREREQUISITE (~185 LOC in tmp-train/mvd/train_grpo_rlvr.py MUST be committed & pushed to origin/master first):
      1. Fix half-wired --ppo-epochs=2 stub (true 2-epoch PPO loop over cached old_log_probs)
      2. Fix silent ~5x KL dilution in compute_grpo_loss via --loss-norm token
      3. Add DAPO asymmetric clipping (--clip-low 0.20 --clip-high 0.28)
      4. Add stratified sampling temperature (--temp-spread 0.30 => T_g in [0.70, 1.00]) +
         1x non-NC zero-var retry (--zero-var-retries 1 --zero-var-temp-step 0.30)
      5. Add Cosine LR (--warmup-steps 20 --min-lr-ratio 0.10) + Policy EMA (--ema-decay 0.995)

    Strictly provisions H100 -> A100 ONLY (zero L4 fallback). Supports -ReuseExistingSession for hot-swap
    on an already-live H100/A100 Colab VM and -DryRun for zero-CU staging verification.
#>
param(
    [string]$sess = "exp-l6-dapo-slot1",
    [string]$InitHfPath = "checkpoints/iter25_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "exp_l6_dapo_adaptive_rlvr",
    [switch]$ReuseExistingSession,
    [switch]$DryRun,
    [switch]$SkipPrereqCheck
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

# Verify ~185 LOC train_grpo_rlvr.py prerequisite flags exist before spending Colab CU
if (-not $SkipPrereqCheck) {
    $trainerPath = "tmp-train\mvd\train_grpo_rlvr.py"
    $trainerText = Get-Content -Raw -Path $trainerPath
    $requiredFlags = @(
        "--clip-low",
        "--clip-high",
        "--loss-norm",
        "--temp-spread",
        "--zero-var-retries",
        "--zero-var-temp-step",
        "--warmup-steps",
        "--min-lr-ratio",
        "--ema-decay"
    )
    $missingFlags = @($requiredFlags | Where-Object { $trainerText -notmatch [regex]::Escape($_) })
    if ($missingFlags.Count -gt 0) {
        throw "PREREQUISITE NOT MET: $trainerPath is missing EXP-L6-DAPO flags ($($missingFlags -join ', ')). Implement, test, commit, and push the ~185 LOC train_grpo_rlvr.py prerequisite first (or pass -SkipPrereqCheck only for spec dry-runs)."
    }
}

$specDir = "D:\tmp\colab-exp-l6-dapo"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-L6-DAPO (DAPO-Adaptive RLVR from iter25_s2 6k, ReuseExistingSession=$ReuseExistingSession, HEAD=$gitCommit) -> $specDir"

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
        "--verifier-version", "v23",
        "--enable-v23-struct-rewards",
        "--grad-accum", "2",
        "--dr-grpo",
        "--zero-var-skip",
        "--hw-curriculum",
        "--photo-aug-prob", "0.50",
        "--unlabeled-frac", "0.30",
        "--group-size", "4",
        "--top-p", "0.95",
        "--kl-beta", "0.05",
        "--lr", "4e-6",
        "--ppo-epochs", "2",
        "--clip-low", "0.20",
        "--clip-high", "0.28",
        "--loss-norm", "token",
        "--temperature", "0.85",
        "--temp-spread", "0.30",
        "--zero-var-retries", "1",
        "--zero-var-temp-step", "0.30",
        "--warmup-steps", "20",
        "--min-lr-ratio", "0.10",
        "--ema-decay", "0.995",
        "--max-steps", "400",
        "--save-every", "200",
        "--save-every-minutes", "5.0",
        "--log-every", "5",
        "--grad-checkpoint",
        "--bf16",
    ],
}

out_json = spec_dir / "run_spec_grpo_l2b.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-l6-dapo-stager] Wrote {out_json} ({len(data_shards)} verified HF shards, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_grpo_l6_dapo_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-L6-DAPO spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT touched."
    exit 0
}

$ErrorActionPreference = "Continue"
if ($ReuseExistingSession) {
    Write-Output "[$sess] Hot-swapping live Colab VM '$sess' via restart-kernel (zero 503 wait!)..."
    & .\.venv\Scripts\colab.exe restart-kernel -s $sess
    if ($LASTEXITCODE -ne 0) { throw "colab restart-kernel -s $sess failed (rc=$LASTEXITCODE)" }
    Start-Sleep -Seconds 5
    # Free old scratch to guarantee ample disk headroom for GRPO shards
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 120 -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['/content/runs', '/content/data/iter25']]; print('Cleaned old scratch; disk:', shutil.disk_usage('/content'))"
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

$remoteScript = "experiments\2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled\colab_remote_grpo_l2b.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_grpo_l2b.json" /content/run_spec_grpo_l2b.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_grpo_l2b.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-L6-DAPO (DAPO-Adaptive RLVR from iter25_s2 6k -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_grpo_l2b.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
