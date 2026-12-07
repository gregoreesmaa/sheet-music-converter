param(
    [string]$sess = "hw-gold-l4-slot2",
    [string]$CkptHfPath = "checkpoints/iter27_s2/milestones/step_006000_ema.pt",
    [string]$HfOutPrefix = "datasets/hw_gold_colab_burst",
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

$specDir = "D:\tmp\colab-hw-gold-l4"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging HW GOLD Colab L4 Burst (3,776 pages across 3 tarballs, iter27_s2 6k --tf-refine --use-mtp-spec --dtype bf16 -> HF $HfOutPrefix/, HEAD=$gitCommit)"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
ckpt_hf = sys.argv[2]
hf_out_prefix = sys.argv[3]
git_commit = sys.argv[4]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

shards = [
    "staging/hw_gold_align_shards/onb_gold1_shard0.tar",
    "staging/hw_gold_align_shards/onb_gold1_shard1.tar",
    "staging/hw_gold_align_shards/nifc_partbooks_standalone.tar",
]
missing = [p for p in [ckpt_hf, *shards] if p not in all_files]
if missing:
    raise RuntimeError(f"Missing required HF artifacts: {missing}")

spec = {
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "mscz_repo_url": "https://github.com/gregoreesmaa/mscz-rs.git",
    "mscz_branch": "main",
    "ckpt_hf_path": ckpt_hf,
    "shards": shards,
    "hf_out_prefix": hf_out_prefix,
    "git_commit": git_commit,
}
out_json = spec_dir / "run_spec_hw_gold_l4.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[hw-gold-l4-stager] Wrote {out_json} (3 verified tarballs + ckpt={ckpt_hf} -> HF {hf_out_prefix}/)")
'@

$specGenPath = "$specDir\_gen_hw_gold_l4_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $CkptHfPath $HfOutPrefix $gitCommit
if ($LASTEXITCODE -ne 0) { throw "HW GOLD L4 spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$sess] -DryRun complete. Spec staged in $specDir; Colab VM NOT provisioned."
    exit 0
}

# Cheap L4 (~1.6 CU/hr, BF16 native!) on Slot 2 — NEVER touches iter28-slot1!
$env:COLAB_CLI_ASSIGN_RETRIES = "0"
$ErrorActionPreference = "Continue"
$created = $false
for ($round = 1; $round -le 20; $round++) {
    Write-Output "[$sess] Round $round/20: Attempting Colab GPU=L4 for $sess..."
    & .\.venv\Scripts\colab.exe new -s $sess --gpu L4
    if ($LASTEXITCODE -eq 0) {
        Write-Output "[$sess] Provisioned L4 for $sess!"
        $created = $true
        break
    }
    Write-Output "[$sess] Transient 503 on L4; waiting 45s before retry..."
    Start-Sleep -Seconds 45
}
if (-not $created) {
    Write-Error "Failed to provision L4 for $sess after 20 rounds"
    exit 1
}

$remoteScript = "experiments\2026-12-07T23-50-hw-gold-colab-l4-burst\colab_remote_hw_gold_l4.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_hw_gold_l4.json" /content/run_spec_hw_gold_l4.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_hw_gold_l4.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching HW GOLD Colab L4 Burst (3,776 pages -> HF $HfOutPrefix/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_hw_gold_l4.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
