param(
    [string]$sess = "exp-v3-04-slot2",
    [string]$InitHfPath = "checkpoints/iter27_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "joint_sft_rlvr_a100_gate_20s",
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

$specDir = "D:\tmp\colab-joint-gate"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging Joint SFT+RLVR A100 20-Step Perf Gate (Init=$InitHfPath, Reuse=$ReuseExistingSession, KeepSession=$KeepSession, HEAD=$gitCommit) -> $specDir"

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

unlabeled_tar_hf = "datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar"
unlabeled_manifest_hf = "datasets/rlvr/rlvr_megacorp_unlabeled_10k.jsonl"
required = [init_hf_path, unlabeled_tar_hf, unlabeled_manifest_hf]
missing = [p for p in required if p not in all_files]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

spec = {
    "tag": tag,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "sft_manifest_path": "/content/data/iter26_delta/uni_fullpage_iter26_colab.jsonl",
    "unlabeled_tar_hf": unlabeled_tar_hf,
    "unlabeled_manifest_hf": unlabeled_manifest_hf,
    "git_commit": git_commit,
    "train_args": [
        "--preset", "iter16_pro200m",
        "--bf16",
        "--batch-size", "2",
        "--rlvr-batch-size", "1",
        "--max-width", "1024",
        "--max-height", "1536",
        "--num-workers", "4",
        "--lr", "1.0e-4",
        "--ema-decay", "0.992",
        "--max-steps", "20",
        "--warmup-steps", "4",
        "--milestones", "20",
        "--save-every-minutes", "15",
        "--log-every", "1",
        "--rlvr-every", "5",
        "--rlvr-warmup-steps", "4",
        "--rlvr-group-size", "4",
        "--rlvr-max-gen-len", "1536",
        "--rlvr-loss-scale", "0.50",
        "--rlvr-nc-frac", "0.10",
        "--rlvr-unlabeled-frac", "0.50",
        "--rlvr-ref-sync-every", "15",
        "--rlvr-expr-preserve-weight", "0.25",
        "--struct-token-loss-weight", "3.0",
        "--state-token-loss-weight", "2.5",
        "--sys-y-loss-weight", "0.25",
        "--ppo-epochs", "2",
        "--clip-low", "0.20",
        "--clip-high", "0.28",
        "--dense-prm-alpha", "0.35",
        "--mvsc-zoomed-anchor",
        "--seed", "20261207",
    ],
}

out_json = spec_dir / "run_spec_joint_gate.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[joint-gate-stager] Wrote {out_json} (20 SFT + 4 interleaved RLVR-Next + 1 ref-sync, init={init_hf_path}, all 3 HF artifacts VERIFIED!)")
'@

$specGenPath = "$specDir\_gen_joint_gate_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $gitCommit
if ($LASTEXITCODE -ne 0) { throw "Joint gate spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT touched."
    exit 0
}

$ErrorActionPreference = "Continue"
if ($ReuseExistingSession) {
    Write-Output "[$sess] Hot-swapping live Colab VM '$sess' via restart-kernel (zero 503 wait, pre-hydrated iter25+iter26 SSD!)..."
    & .\.venv\Scripts\colab.exe restart-kernel -s $sess
    if ($LASTEXITCODE -ne 0) { throw "colab restart-kernel -s $sess failed (rc=$LASTEXITCODE)" }
    Start-Sleep -Seconds 5
    $cleanPy = "$specDir\_clean_runs.py"
    [System.IO.File]::WriteAllText($cleanPy, "import shutil`nshutil.rmtree('/content/runs', ignore_errors=True)`nprint('Cleaned old /content/runs; kept /content/data intact; disk:', shutil.disk_usage('/content'))`n", (New-Object System.Text.UTF8Encoding($false)))
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 120 -f $cleanPy
} else {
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

$remoteScript = "experiments\2026-12-07T08-45-joint-sft-rlvr-a100-gate\colab_remote_joint_gate.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_joint_gate.json" /content/run_spec_joint_gate.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_joint_gate.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching 20-Step Joint SFT+RLVR A100 Perf & Stability Gate ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_joint_gate.py exited with rc=$rc"
    exit $rc
} finally {
    if (-not $KeepSession) {
        & .\.venv\Scripts\colab.exe stop -s $sess
    } else {
        Write-Output "[$sess] -KeepSession set: keeping warm A100 '$sess' alive for immediate iter28_s2 hot-swap!"
    }
}
