param(
    [string]$sess = "iter26-slot2",
    [string]$InitHfPath = "checkpoints/iter25_s2/milestones/step_004000_ema.pt",
    [string]$Tag = "iter26_s2",
    [switch]$PureCE,
    [switch]$PureCEKeepSysStruct,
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

$specDir = "D:\tmp\colab-iter26"
New-Item -ItemType Directory -Force -Path $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
if ($PureCEKeepSysStruct -and $Tag -eq "iter26_s2") {
    $Tag = "iter26b_s2"
}
$modeFlag = if ($PureCEKeepSysStruct) { "pure_ce_keep_sys_struct" } elseif ($PureCE) { "pure_ce" } else { "default" }
Write-Output "[$sess] Staging Iter 26 (tag=$Tag, mode=$modeFlag, 43,722 strict v4 rows, 6k steps, H100/A100 ONLY, HEAD=$gitCommit) -> $specDir"

$specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
init_hf_path = sys.argv[2]
tag = sys.argv[3]
mode_flag = sys.argv[4]
git_commit = sys.argv[5]

repo_id = "gregoreesmaa/sheet-music-converter-omr"
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

manifest_hf_path = "datasets/iter26_delta_shards/uni_fullpage_iter26_colab.jsonl"
iter25_tars = [f for f in all_files if f.startswith("datasets/iter25_shards/shards/") and f.endswith(".tar")]
iter26_delta_tars = [f for f in all_files if f.startswith("datasets/iter26_delta_shards/shards/") and f.endswith(".tar")]
if not iter25_tars:
    raise RuntimeError("No datasets/iter25_shards/shards/*.tar found on HF!")
if not iter26_delta_tars:
    raise RuntimeError("No datasets/iter26_delta_shards/shards/*.tar found on HF yet!")

data_shards = [
    *[[t, "iter25"] for t in iter25_tars],
    *[[t, "iter26_delta"] for t in iter26_delta_tars],
    ["datasets/exp_u02/real_substrates_bank_v1.tar", "exp_u02/substrates"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "rism_style_1500"],
]

missing = [p for p in [init_hf_path, manifest_hf_path, *[s[0] for s in data_shards]] if p not in all_set]
if missing:
    raise RuntimeError(f"Missing required HF files: {missing}")

if mode_flag == "pure_ce_keep_sys_struct":
    # iter26b_s2: EXP-Z1 Pure-CE + KEEP InkTokenRouterV2 + KEEP SysYHead/sys_count_head (0.25)
    # + KEEP struct-token-loss-weight 3.0 + KEEP EXP-U05 KL-Lock 0.25 (fixes iter26_s2 sys_count_pred=None!)
    overrides = [
        "stratified-preset=v11_iter26",
        "max-image-repeats=7",
        "real-substrate-prob=0.40",
        "muon-lr=1.5e-4",
        "lr=1.0e-4",
        "warmup-steps=300",
        "wsd-decay-frac=0.30",
        "min-lr-ratio=0.05",
        "tok-dropout=0.12",
        "dynamic-routing=true",
        "saliency-loss-weight=0.10",
        "pseudo-struct-rkl-weight=0.25",
        "pseudo-struct-rkl-temp=1.0",
        "text-aux-loss-weight=0.75",
        "state-token-loss-weight=1.0",
        "expr-token-loss-weight=1.5",
        "struct-token-loss-weight=3.0",
        "mtp-loss-weight=0.0",
        "bd3-repair-weight=0.0",
        "stroke-hog-weight=0.0",
        "sys-y-loss-weight=0.25",
        "sys-count-loss-weight=0.25",
        "staff-seg-loss-weight=0.0",
        "use-sys-y-aux=true",
        "use-sys-count-aux=true",
        "use-staff-seg-aux=false",
        "no-use-staff-seg-aux=true",
        "label-smoothing=0.0",
        "cass-prob=0.0",
        "cass-batch-prob=0.0",
        "mixstyle-prob=0.0",
        "torch-compile=false",
    ]
elif mode_flag == "pure_ce":
    # EXP-Z1 recipe: Pure-CE + KEEP InkTokenRouterV2 dynamic_routing & saliency_loss + KEEP EXP-U05 KL-Lock 0.25
    overrides = [
        "stratified-preset=v11_iter26",
        "max-image-repeats=7",
        "real-substrate-prob=0.40",
        "muon-lr=1.5e-4",
        "lr=1.0e-4",
        "warmup-steps=300",
        "wsd-decay-frac=0.30",
        "min-lr-ratio=0.05",
        "tok-dropout=0.12",
        "dynamic-routing=true",
        "saliency-loss-weight=0.10",
        "pseudo-struct-rkl-weight=0.25",
        "pseudo-struct-rkl-temp=1.0",
        "text-aux-loss-weight=0.75",
        "state-token-loss-weight=1.0",
        "expr-token-loss-weight=1.5",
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
else:
    overrides = [
        "stratified-preset=v11_iter26",
        "max-image-repeats=7",
        "pseudo-struct-rkl-weight=0.25",
        "pseudo-struct-rkl-temp=1.0",
        "real-substrate-prob=0.40",
        "muon-lr=1.5e-4",
        "lr=1.0e-4",
        "warmup-steps=300",
        "wsd-decay-frac=0.30",
        "min-lr-ratio=0.05",
        "text-aux-loss-weight=0.75",
        "expr-token-loss-weight=1.5",
        "struct-token-loss-weight=3.0",
        "tok-dropout=0.12",
        "torch-compile=false",
    ]

spec = {
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "recipe": "iter20",
    "stage": "stage2",
    "steps": 6000,
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": init_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "data_shards": data_shards,
    "input_flags": {
        "--fullpage-manifest": "/content/data/iter26_delta/uni_fullpage_iter26_colab.jsonl",
        "--rism-style-dir": "/content/data/rism_style_1500",
        "--real-substrate-dir": "/content/data/exp_u02/substrates",
    },
    "overrides": overrides,
    "milestones": [2000, 4000, 6000],
    "git_commit": git_commit,
}

out_json = spec_dir / "run_spec_iter26.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[iter26-stager] Wrote {out_json} ({len(iter25_tars)} iter25 shards + {len(iter26_delta_tars)} iter26_delta shards + EXP-U02 + RISM, tag={tag}, mode={mode_flag}, init={init_hf_path})")
'@

$specGenPath = "$specDir\_gen_iter26_spec.py"
[System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
& .\.venv\Scripts\python.exe $specGenPath $specDir $InitHfPath $Tag $modeFlag $gitCommit
if ($LASTEXITCODE -ne 0) { throw "Iter 26 spec generation failed (rc=$LASTEXITCODE)" }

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

$remoteScript = "experiments\2026-12-05T16-00-iter26-s2\colab_remote_iter26.py"
try {
    & .\.venv\Scripts\colab.exe upload -s $sess "$specDir\run_spec_iter26.json" /content/run_spec_iter26.json
    if ($LASTEXITCODE -ne 0) { throw "upload run_spec_iter26.json failed (rc=$LASTEXITCODE)" }
    & .\.venv\Scripts\colab.exe upload -s $sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
    if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

    Write-Output "[$sess] === Launching Iter 26 (20-step perf gate + 6,000 steps -> HF checkpoints/$Tag/) ==="
    & .\.venv\Scripts\colab.exe exec -s $sess --timeout 0 -f $remoteScript
    $rc = $LASTEXITCODE
    Write-Output "[$sess] colab_remote_iter26.py exited with rc=$rc"
    exit $rc
} finally {
    & .\.venv\Scripts\colab.exe stop -s $sess
}
