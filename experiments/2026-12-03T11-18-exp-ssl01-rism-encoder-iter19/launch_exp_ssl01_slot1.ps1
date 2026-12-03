param(
    [string]$sess = "exp-ssl01-slot1",
    [string]$InitHfPath = "checkpoints/iter19_s2/milestones/step_002000_ema.pt",
    [string]$Tag = "exp_ssl01_rism_encoder_iter19",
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

$specDir = "D:\tmp\colab-exp-ssl01"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-SSL-01 (Supervised-Init RISM Encoder SSL, HEAD=$gitCommit) -> $specDir"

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

unlabeled_tar_hf = "datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar"
for req in (init_hf_path, unlabeled_tar_hf):
    if req not in all_files:
        raise RuntimeError(f"Required HF file missing: {req}")

spec = {
    "tag": tag,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "init_hf_path": init_hf_path,
    "unlabeled_tar_hf": unlabeled_tar_hf,
    "seed": 42,
    "git_commit": git_commit,
    "train_args": [
        "--preset", "iter15_pro200m",
        "--steps", "2000",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--max-dim", "1280",
        "--optimizer", "muon",
        "--lr", "1e-4",
        "--weight-decay", "0.04",
        "--warmup-steps", "100",
        "--gram-weight", "0.5",
        "--gram-max-tokens", "512",
        "--stroke-hog-weight", "0.25",
        "--router-cons-weight", "0.2",
        "--router-loss-mode", "kl",
        "--vicreg-var-weight", "1.0",
        "--vicreg-cov-weight", "0.04",
        "--min-mem-erank", "8.0",
        "--erank-collapse-patience", "2",
        "--erank-collapse-action", "stop",
        "--bf16",
        "--grad-checkpoint",
        "--save-every", "500",
        "--save-every-minutes", "5.0",
        "--log-every", "25",
        "--seed", "42",
    ],
}

out_json = spec_dir / "run_spec_ssl01.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-ssl01-stager] Wrote {out_json} (init={init_hf_path}, tar={unlabeled_tar_hf})")
'@

$specGenPath = "$specDir\_gen_ssl01_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-SSL-01 spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT provisioned."
    exit 0
}

# Provision Colab Slot 1 (A100 -> H100 -> L4 fallback, 20 rounds)
$env:COLAB_CLI_ASSIGN_RETRIES = "0"
$ErrorActionPreference = "Continue"
$created = $false
for ($round = 1; $round -le 20; $round++) {
    foreach ($gpu in @("A100", "H100", "L4")) {
        Write-Output "[$sess] Round $round/20: Attempting Colab GPU=$gpu for $sess..."
        & .\.venv\Scripts\colab.exe new -s $sess --gpu $gpu
        if ($LASTEXITCODE -eq 0) {
            Write-Output "[$sess] Provisioned $gpu for $sess!"
            $created = $true
            break
        }
        Start-Sleep -Seconds 5
    }
    if ($created) { break }
    Write-Output "[$sess] Transient 503 on A100/H100/L4; waiting 60s before retry..."
    Start-Sleep -Seconds 60
}
if (-not $created) {
    Write-Error "Failed to provision A100/H100/L4 for $sess after 20 rounds"
    exit 1
}

$remoteScript = "experiments\2026-12-03T11-18-exp-ssl01-rism-encoder-iter19\colab_remote_ssl01.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_ssl01.json" /content/run_spec_ssl01.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_ssl01.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-SSL-01 Supervised-Init RISM Encoder SSL (2000 steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 21600 -f $remoteScript
    $sslRc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_ssl01.py exited with rc=$sslRc"
    exit $sslRc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
