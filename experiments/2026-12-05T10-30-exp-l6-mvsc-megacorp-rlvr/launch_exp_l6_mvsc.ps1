param(
    [string]$sess = "exp-l6-mvsc",
    [string]$InitHfPath = "checkpoints/iter25_s2/milestones/step_006000_ema.pt",
    [string]$Tag = "exp_l6_mvsc_megacorp_rlvr",
    [string]$UnlabeledShardHfPath = "datasets/exp_l6/rlvr_megacorp_unlabeled_10k.tar",
    [switch]$ReuseExistingSession,
    [switch]$SkipPhase0Check,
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

$specDir = "D:\tmp\colab-exp-l6-mvsc"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

# Enforce mandatory 0-CU Phase-0 Spearman pre-gate before spending Colab CU
$phase0GatePath = "$specDir\phase0_mvsc_gate.json"
if (-not $DryRun -and -not $SkipPhase0Check) {
    if (-not (Test-Path $phase0GatePath)) {
        throw "BLOCKED by Phase-0 0-CU pre-gate: missing $phase0GatePath. Run 4-view iter25_s2 6k CPU/local check on 20 HWM pages and require Spearman rho >= +0.45 and compile_ok_rate in [0.35, 0.90] first."
    }
    $gate = Get-Content -Raw -Path $phase0GatePath | ConvertFrom-Json
    if (-not $gate.passed -or [double]$gate.spearman_rho -lt 0.45 -or [double]$gate.compile_ok_rate -lt 0.35 -or [double]$gate.compile_ok_rate -gt 0.90) {
        throw "BLOCKED by Phase-0 0-CU pre-gate: passed=$($gate.passed), spearman_rho=$($gate.spearman_rho), compile_ok_rate=$($gate.compile_ok_rate)"
    }
    Write-Output "[$sess] Phase-0 0-CU pre-gate PASSED (rho=$($gate.spearman_rho), compile_ok_rate=$($gate.compile_ok_rate))"
}

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[$sess] Staging EXP-L6-MVSC (4-view symbolic self-consistency + Rust compile gate on rlvr_megacorp_unlabeled_10k.tar, ReuseExistingSession=$ReuseExistingSession, HEAD=$gitCommit) -> $specDir"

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
unlabeled_hf_path = sys.argv[5]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

if init_hf_path not in all_files:
    raise RuntimeError(f"Warm-start checkpoint missing on HF: {init_hf_path}")

# Auto-discover rlvr_megacorp_unlabeled_10k.tar if uploaded under another HF prefix
if unlabeled_hf_path not in all_files:
    matches = sorted(f for f in all_files if f.endswith("rlvr_megacorp_unlabeled_10k.tar"))
    if matches:
        unlabeled_hf_path = matches[0]
        print(f"[exp-l6-mvsc-stager] Auto-discovered unlabeled shard on HF: {unlabeled_hf_path}")

data_shards = [
    ["datasets/exp_l2b/exp_l2b_labeled_curriculum.tar", "exp_l2b_labeled"],
    ["datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar", "exp_d8_shard04"],
    [unlabeled_hf_path, "exp_l2b_unlabeled"],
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
        "--unlabeled-multiview",
        "--unlabeled-compile-gate",
        "--group-size", "4",
        "--temperature", "0.85",
        "--top-p", "0.95",
        "--clip-eps", "0.2",
        "--kl-beta", "0.05",
        "--lr", "4e-6",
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
print(f"[exp-l6-mvsc-stager] Wrote {out_json} ({len(data_shards)} verified HF shards, unlabeled={unlabeled_hf_path}, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_grpo_l6_mvsc_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $gitCommit $UnlabeledShardHfPath
if ($LASTEXITCODE -ne 0) { throw "EXP-L6-MVSC spec generation failed (rc=$LASTEXITCODE)" }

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
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 120 -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['/content/runs', '/content/data/exp_l2b_unlabeled', '/content/data/.extracted']]; print('Cleaned stale scratch; disk:', shutil.disk_usage('/content'))"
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

    Write-Output "[$sess] === Launching EXP-L6-MVSC (4-view MVSC + Rust compile gate on rlvr_megacorp_unlabeled_10k.tar -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_grpo_l2b.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
