param(
    [string]$SessionName = "exp-v3-01-slot1",
    [string]$BaseCkptHfPath = "checkpoints/iter27_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "exp_l6c_unified_10k_iter27_6k",
    [string]$ResumeHfRevision = "",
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

$specDir = "D:\tmp\colab-exp-l6c-unified"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$SessionName] Staging EXP-L6c (RLVR-Next + 5f5ba4d + --mvsc-zoomed-anchor on 10k pure-HW, 400-step cap, Base=$BaseCkptHfPath, Reuse=$ReuseExistingSession, HEAD=$gitCommit) -> $specDir"

$dryRunFlag = if ($DryRun) { "1" } else { "0" }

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
resume_hf_revision = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] not in ("", "NONE") else None
dry_run = (sys.argv[6] == "1") if len(sys.argv) > 6 else False

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

data_shards = [
    ["datasets/exp_l2b/exp_l2b_labeled_curriculum.tar", "exp_l2b_labeled"],
    ["datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar", "exp_d8_shard04"],
    ["datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar", "rlvr_10k"],
]
exp_d8_manifest_hf = "datasets/iter20/exp_d8_hwsim_v01014_full/manifest_shard_04.jsonl"
unlabeled_manifest_hf = "datasets/rlvr/rlvr_megacorp_unlabeled_10k.jsonl"

required_data = [exp_d8_manifest_hf, unlabeled_manifest_hf, *[s[0] for s in data_shards]]
missing_data = [p for p in required_data if p not in all_files]
if missing_data:
    raise RuntimeError(f"Missing required HF data files: {missing_data}")

if init_hf_path not in all_files:
    if dry_run:
        print(f"[exp-l6c-stager] NOTE (-DryRun): init ckpt {init_hf_path} not uploaded yet (expected at iter27_s2 step 6000); all 5 data/manifest files VERIFIED on HF!")
    else:
        raise RuntimeError(f"Missing required HF init checkpoint: {init_hf_path}")

spec = {
    "tag": tag,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "init_hf_path": init_hf_path,
    "resume_hf_revision": resume_hf_revision,
    "data_shards": data_shards,
    "exp_d8_manifest_hf": exp_d8_manifest_hf,
    "unlabeled_manifest_hf": unlabeled_manifest_hf,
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
        "--zero-var-retries", "1",
        "--ppo-epochs", "2",
        "--loss-norm", "token",
        "--kl-token-mean",
        "--clip-low", "0.20",
        "--clip-high", "0.28",
        "--stratified-temps", "0.6,0.8,1.0,1.2",
        "--dense-prm",
        "--dense-prm-alpha", "0.35",
        "--unlabeled-multiview",
        "--unlabeled-compile-gate",
        "--mvsc-zoomed-anchor",
        "--expr-preserve-weight", "0.25",
        "--hw-curriculum",
        "--photo-aug-prob", "0.50",
        "--unlabeled-frac", "0.30",
        "--group-size", "4",
        "--temperature", "0.85",
        "--top-p", "0.95",
        "--kl-beta", "0.05",
        "--lr", "4e-6",
        "--warmup-steps", "20",
        "--min-lr-ratio", "0.1",
        "--ema-decay", "0.995",
        "--max-steps", "400",
        "--save-every", "200",
        "--save-every-minutes", "10",
        "--log-every", "5",
        "--grad-checkpoint",
        "--bf16",
    ],
}

out_json = spec_dir / "run_spec_exp_l6_unified.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-l6c-stager] Wrote {out_json} (3 verified HF shards + --mvsc-zoomed-anchor, 400-step cap, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_exp_l6c_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
$revArg = if ($ResumeHfRevision) { $ResumeHfRevision } else { "NONE" }
& .\.venv\Scripts\python.exe $specGenPath $specDir $BaseCkptHfPath $Tag $gitCommit $revArg $dryRunFlag
if ($LASTEXITCODE -ne 0) { throw "EXP-L6c spec generation failed (rc=$LASTEXITCODE)" }

if ($DryRun) {
    Write-Output "[$SessionName] -DryRun complete. Spec staged in $specDir; Colab VM NOT touched."
    exit 0
}

$ErrorActionPreference = "Continue"
if ($ReuseExistingSession) {
    Write-Output "[$SessionName] Hot-swapping live Colab VM '$SessionName' via restart-kernel (zero 503 wait!)..."
    & .\.venv\Scripts\colab.exe restart-kernel -s $SessionName
    if ($LASTEXITCODE -ne 0) { throw "colab restart-kernel -s $SessionName failed (rc=$LASTEXITCODE)" }
    Start-Sleep -Seconds 5
    $cleanPy = "$specDir\_clean_scratch.py"
    [System.IO.File]::WriteAllText($cleanPy, "import shutil`nfor p in ['/content/runs', '/content/data/iter25', '/content/data/iter26_delta', '/content/data/iter27_delta']: shutil.rmtree(p, ignore_errors=True)`nprint('Cleaned old SFT scratch; disk:', shutil.disk_usage('/content'))`n", (New-Object System.Text.UTF8Encoding($false)))
    & .\.venv\Scripts\colab.exe exec -s $SessionName --timeout 120 -f $cleanPy
} else {
    $env:COLAB_CLI_ASSIGN_RETRIES = "0"
    $created = $false
    for ($round = 1; $round -le 30; $round++) {
        foreach ($gpu in @("H100", "A100")) {
            Write-Output "[$SessionName] Round $round/30: Attempting Colab GPU=$gpu for $SessionName..."
            & .\.venv\Scripts\colab.exe new -s $SessionName --gpu $gpu
            if ($LASTEXITCODE -eq 0) {
                Write-Output "[$SessionName] Provisioned $gpu for $SessionName!"
                $created = $true
                break
            }
            Start-Sleep -Seconds 5
        }
        if ($created) { break }
        Write-Output "[$SessionName] Transient 503 on H100/A100; waiting 60s before retry..."
        Start-Sleep -Seconds 60
    }
    if (-not $created) {
        Write-Error "Failed to provision H100/A100 for $SessionName after 30 rounds"
        exit 1
    }
}

$remoteScript = "experiments\2026-12-05T16-45-exp-l6-rlvr-next-10k\colab_remote_exp_l6_unified.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $SessionName "$specDir\run_spec_exp_l6_unified.json" /content/run_spec_exp_l6_unified.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_exp_l6_unified.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $SessionName "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$SessionName] === Launching EXP-L6c (20-step perf gate + 400-step RLVR-Next + --mvsc-zoomed-anchor -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $SessionName --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$SessionName] colab_remote_exp_l6_unified.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $SessionName
}
