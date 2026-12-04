param(
    [string]$sess = "exp-l4-clean-rlvr-v24",
    [string]$InitHfPath = "checkpoints/iter24_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "exp_l4_clean_rlvr_v24",
    [int]$MaxSteps = 250,
    [int]$SaveEvery = 50,
    [int]$PerfGateSteps = 5,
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

$specDir = "D:\tmp\colab-exp-l4"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-L4 (v24_clean 3-term smooth multiplicative RLVR, 0% unlab, ga=8, H100/A100 ONLY, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
init_hf_path = sys.argv[2]
tag = sys.argv[3]
max_steps = int(sys.argv[4])
save_every = int(sys.argv[5])
perf_gate_steps = int(sys.argv[6])
git_commit = sys.argv[7]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

manifest_hf_path = "datasets/iter24/uni_fullpage_iter24_colab.jsonl"
iter24_tars = [f for f in all_files if f.startswith("datasets/iter24/shards/") and f.endswith(".tar")]
if not iter24_tars:
    raise RuntimeError("No datasets/iter24/shards/*.tar found on HF yet!")

data_shards = [[t, "iter24"] for t in iter24_tars]
missing = [p for p in [init_hf_path, manifest_hf_path, *[s[0] for s in data_shards]] if p not in all_set]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

spec = {
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "max_steps": max_steps,
    "save_every": save_every,
    "perf_gate_steps": perf_gate_steps,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "data_shards": data_shards,
    "git_commit": git_commit,
}

out_json = spec_dir / "run_spec_exp_l4.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-l4-stager] Wrote {out_json} ({len(iter24_tars)} iter24 shards, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_exp_l4_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $MaxSteps $SaveEvery $PerfGateSteps $gitCommit
if ($LASTEXITCODE -ne 0) { throw "EXP-L4 spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT provisioned."
    exit 0
}

if (-not $ReuseExistingSession) {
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
} else {
    Write-Output "[$sess] Reusing warm existing Colab session $sess..."
}

$remoteScript = "experiments\2026-12-04T16-20-exp-l4-clean-rlvr-v24\colab_remote_exp_l4.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_exp_l4.json" /content/run_spec_exp_l4.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_exp_l4.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching EXP-L4 (20-step perf gate + $MaxSteps steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_exp_l4.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
