<#
.SYNOPSIS
    End-to-end driver outline for EXP-L-REST01 (Outer-Loop ReST^EM RLVR -> KL-Locked SFT -> RLVR).
    Stages:
      - HarvestLocal  : 0 CU Stream A hard-labeled harvest on local RTX 4080 SUPER (BF16, --no-cudnn)
      - HarvestKaggle : 0 CU Stream B >=3/4-consensus harvest on free Kaggle 2x T4 (FP16-only)
      - VerifyGate0   : 0 CU Gate 0 yield + blind eyeball QA verification before any CU spend
      - SftProxy      : ~14 CU 2k-step KL-Locked SFT proxy on Colab H100 -> A100 ONLY (zero L4 fallback)
      - RlvrBurst     : Gate-1-gated fresh 400-step RLVR burst outline on Colab H100 -> A100 ONLY
      - All           : Runs HarvestLocal -> HarvestKaggle -> VerifyGate0 -> SftProxy sequentially
#>
param(
    [ValidateSet("All", "HarvestLocal", "HarvestKaggle", "VerifyGate0", "SftProxy", "RlvrBurst")]
    [string]$Stage = "SftProxy",
    [string]$Sess = "exp-l-rest01-proxy",
    [string]$RefHfPath = "checkpoints/exp_l5b_grpo_v23_iter25_6k/step_000400.pt",
    [string]$UnlabeledTarHfPath = "datasets/exp_l6/rlvr_megacorp_unlabeled_10k.tar",
    [string]$Tag = "exp_l_rest01_sft_2k",
    [switch]$ReuseExistingSession,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
Set-Location C:\Users\grego\projects\sheet-music-converter

# Zero bytes on C: (all HF caches, staging, and temp on D:)
$env:HF_HOME = "D:\tmp\rerender_full\cache\hf_home"
$env:HF_HUB_CACHE = "D:\tmp\rerender_full\cache\hf_home\hub"
$env:HF_XET_CACHE = "D:\tmp\rerender_full\cache\hf_home\xet"
$env:HF_XET_HIGH_PERFORMANCE = "1"
$env:HF_TOKEN_PATH = "$env:USERPROFILE\.cache\huggingface\token"
$env:TEMP = "D:\tmp\rerender_full\tmp"
$env:TMP = "D:\tmp\rerender_full\tmp"

$expDir = $PSScriptRoot
$cfgPath = Join-Path $expDir "config.json"
if (-not (Test-Path $cfgPath)) { throw "Missing config.json at $cfgPath" }
$cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json

$workDir = "D:\tmp\exp-l-rest01"
$specDir = "D:\tmp\colab-exp-l-rest01"
New-Item -ItemType Directory -Force -Path $workDir, "$workDir\logs", "$workDir\ckpts", $specDir | Out-Null

$gitCommit = (git rev-parse HEAD).Trim()
Write-Output "[EXP-L-REST01] Stage=$Stage | Sess=$Sess | Ref=$RefHfPath | HEAD=$gitCommit | DryRun=$DryRun"

function Invoke-HarvestLocal {
    Write-Output "[EXP-L-REST01][0A] Stream A Hard-Labeled Harvest on local RTX 4080 SUPER (0 CU, BF16, --no-cudnn)..."
    $harvestScript = "tmp-train\mvd\harvest_rest_em_rollouts.py"
    $localCkpt = "$workDir\ckpts\exp_l5b_step_000400.pt"
    $inManifest = "$workDir\stream_a_hard_2000.jsonl"
    $outJsonl = "$workDir\stream_a_verified.jsonl"

    $cmdArgs = @(
        "-u", $harvestScript,
        "--stream", "a",
        "--ckpt", $localCkpt,
        "--manifest", $inManifest,
        "--out-jsonl", $outJsonl,
        "--num-rollouts", "$($cfg.stream_a.sampling.num_rollouts)",
        "--temperature", "$($cfg.stream_a.sampling.temperature)",
        "--top-p", "$($cfg.stream_a.sampling.top_p)",
        "--max-len", "$($cfg.stream_a.sampling.max_len)",
        "--require-compile-ok",
        "--min-r-meter", "$($cfg.stream_a.thresholds.r_meter_min)",
        "--require-sys-exact",
        "--min-dp-note-f1", "$($cfg.stream_a.thresholds.dp_note_f1_min)",
        "--min-gain-over-greedy", "$($cfg.stream_a.thresholds.min_gain_over_greedy)",
        "--bf16", "--no-cudnn", "--resume", "--save-every", "50"
    )
    if ($DryRun) {
        Write-Output "[DryRun] Would download $RefHfPath -> $localCkpt and run:"
        Write-Output "  .\.venv\Scripts\python.exe $($cmdArgs -join ' ')"
        Write-Output "[DryRun] Then upload $outJsonl -> HF $($cfg.stream_a.hf_output_jsonl)"
        return
    }
    if (-not (Test-Path $harvestScript)) {
        throw "Harvest script not yet implemented: $harvestScript (implement before live harvest)."
    }
    & .\.venv\Scripts\python.exe @cmdArgs
    if ($LASTEXITCODE -ne 0) { throw "Stream A harvest failed (rc=$LASTEXITCODE)" }
}

function Invoke-HarvestKaggle {
    Write-Output "[EXP-L-REST01][0B] Stream B Unlabeled Real-HW Harvest on free Kaggle 2x T4 (0 CU, FP16-only)..."
    $slug = $cfg.stream_b.kaggle_kernel_slug
    Write-Output "  Target Kernel : $slug"
    Write-Output "  Input HF Tar  : $UnlabeledTarHfPath ($($cfg.stream_b.input_pages_target) pages)"
    Write-Output "  Consensus     : >=$($cfg.stream_b.thresholds.consensus_min_votes)/$($cfg.stream_b.thresholds.consensus_out_of) ($($cfg.stream_b.thresholds.consensus_pair_metric) >= $($cfg.stream_b.thresholds.consensus_pair_min)), compile_ok, r_meter>=$($cfg.stream_b.thresholds.r_meter_min), sys_exact"
    Write-Output "  HF Sync       : every $($cfg.stream_b.hf_sync_every_pages) pages -> $($cfg.stream_b.hf_progress_prefix)"
    if ($DryRun) {
        Write-Output "[DryRun] Would push Kaggle kernel $slug (accelerator=nvidiaTeslaT4, FP16-only) and monitor via 'kaggle kernels status $slug'."
        return
    }
    $kaggleDir = "$workDir\kaggle_stream_b"
    if (-not (Test-Path "$kaggleDir\kernel-metadata.json")) {
        throw "Kaggle kernel directory not staged yet at $kaggleDir (stage kernel-metadata.json + driver script first)."
    }
    & kaggle kernels push -p $kaggleDir
    if ($LASTEXITCODE -ne 0) { throw "kaggle kernels push failed (rc=$LASTEXITCODE)" }
}

function Invoke-VerifyGate0 {
    Write-Output "[EXP-L-REST01][0C] Verifying Gate 0 (Stream A >= $($cfg.gates.gate_0_harvest.min_stream_a_verified), Stream B >= $($cfg.gates.gate_0_harvest.min_stream_b_verified), Blind QA >= $($cfg.gates.gate_0_harvest.blind_eyeball_qa_min_pass_rate))..."
    $qaReport = "$workDir\gate0_blind_qa.json"
    if ($DryRun) {
        Write-Output "[DryRun] Would verify HF $($cfg.stream_a.hf_output_jsonl), $($cfg.stream_b.hf_output_jsonl), and $qaReport."
        return
    }
    if (-not (Test-Path $qaReport)) {
        throw "Gate 0 BLOCKED: Missing blind eyeball QA report at $qaReport (must audit $($cfg.gates.gate_0_harvest.blind_eyeball_qa_sample_size) random pages and achieve >= $($cfg.gates.gate_0_harvest.blind_eyeball_qa_min_pass_rate) before spending Colab CU)."
    }
    $qa = Get-Content $qaReport -Raw | ConvertFrom-Json
    if ([int]$qa.stream_a_verified -lt [int]$cfg.gates.gate_0_harvest.min_stream_a_verified) {
        throw "Gate 0 FAIL: stream_a_verified=$($qa.stream_a_verified) < $($cfg.gates.gate_0_harvest.min_stream_a_verified)"
    }
    if ([int]$qa.stream_b_verified -lt [int]$cfg.gates.gate_0_harvest.min_stream_b_verified) {
        throw "Gate 0 FAIL: stream_b_verified=$($qa.stream_b_verified) < $($cfg.gates.gate_0_harvest.min_stream_b_verified)"
    }
    if ([double]$qa.blind_qa_pass_rate -lt [double]$cfg.gates.gate_0_harvest.blind_eyeball_qa_min_pass_rate) {
        throw "Gate 0 FAIL: blind_qa_pass_rate=$($qa.blind_qa_pass_rate) < $($cfg.gates.gate_0_harvest.blind_eyeball_qa_min_pass_rate)"
    }
    Write-Output "[EXP-L-REST01][0C] Gate 0 PASSED: A=$($qa.stream_a_verified), B=$($qa.stream_b_verified), QA=$($qa.blind_qa_pass_rate)."
}

function Invoke-SftProxy {
    Write-Output "[EXP-L-REST01][1] Staging 2k-step KL-Locked SFT Proxy (~14 CU, Colab H100 -> A100 ONLY)..."

    $specGenPy = @'
import json
import os
import sys
from pathlib import Path
from huggingface_hub import HfApi

spec_dir = Path(sys.argv[1])
cfg_path = Path(sys.argv[2])
ref_hf_path = sys.argv[3]
tag = sys.argv[4]
git_commit = sys.argv[5]
dry_run = sys.argv[6] == "1"

cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
repo_id = cfg["hf_repo"]
token = Path(os.environ["HF_TOKEN_PATH"]).read_text(encoding="utf-8").strip()
api = HfApi(token=token)
all_files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
all_set = set(all_files)

manifest_hf_path = "datasets/iter25_shards/uni_fullpage_iter25_colab.jsonl"
iter_tars = [f for f in all_files if f.startswith("datasets/iter25_shards/shards/") and f.endswith(".tar")]
rest_em_tar = "datasets/exp_l_rest01/rest_em_v1_combined.tar"

data_shards = [
    *[[t, "iter25"] for t in iter_tars],
    [rest_em_tar, "rest_em_v1"],
    ["datasets/exp_u02/real_substrates_bank_v1.tar", "exp_u02/substrates"],
    ["datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar", "rism_style_1500"],
]

required = [ref_hf_path, manifest_hf_path, *[s[0] for s in data_shards]]
missing = [p for p in required if p not in all_set]
if missing and not dry_run:
    raise RuntimeError(f"Missing required HF files for EXP-L-REST01 SFT proxy: {missing}")
elif missing:
    print(f"[DryRun][WARN] Pending HF files (expected after EXP-L5b & Gate 0): {missing}")

hp = cfg["sft_proxy_2k"]["hyperparams"]
kl = cfg["kl_lock"]
overrides = [
    "stratified-preset=v10_iter24",
    f"max-image-repeats={hp['max_image_repeats']}",
    f"pseudo-struct-rkl-weight={kl['pseudo_struct_rkl_weight']}",
    f"pseudo-struct-rkl-temp={kl['pseudo_struct_rkl_temp']}",
    "real-substrate-prob=0.40",
    f"muon-lr={hp['muon_lr']}",
    f"lr={hp['lr']}",
    f"warmup-steps={hp['warmup_steps']}",
    f"wsd-decay-frac={hp['wsd_decay_frac']}",
    f"min-lr-ratio={hp['min_lr_ratio']}",
    f"text-aux-loss-weight={hp['text_aux_loss_weight']}",
    f"struct-token-loss-weight={hp['struct_token_loss_weight']}",
    f"tok-dropout={hp['tok_dropout']}",
    f"gpu-ema-decay={hp['gpu_ema_decay']}",
    f"gpu-ema-every={hp['gpu_ema_every']}",
    f"save-every-minutes={cfg['sft_proxy_2k']['save_every_minutes']}",
    "torch-compile=false",
]

spec = {
    "tag": tag,
    "hf_ckpt_prefix": f"checkpoints/{tag}",
    "recipe": cfg["sft_proxy_2k"]["recipe"],
    "stage": cfg["sft_proxy_2k"]["stage"],
    "steps": cfg["sft_proxy_2k"]["steps"],
    "milestones": cfg["sft_proxy_2k"]["milestones"],
    "repo_id": repo_id,
    "git_repo_url": "https://github.com/gregoreesmaa/sheet-music-converter.git",
    "git_branch": "master",
    "init_hf_path": ref_hf_path,
    "kl_lock_ref_hf_path": ref_hf_path,
    "manifest_hf_path": manifest_hf_path,
    "rest_em_stream_a_hf": cfg["stream_a"]["hf_output_jsonl"],
    "rest_em_stream_b_hf": cfg["stream_b"]["hf_output_jsonl"],
    "rest_em_mix_cap": hp["rest_em_mix_cap"],
    "data_shards": data_shards,
    "overrides": overrides,
    "git_commit": git_commit,
    "seed": 42,
}

out_json = spec_dir / "run_spec_rest_em_sft_2k.json"
out_json.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
print(f"[exp-l-rest01-stager] Wrote {out_json} (steps={spec['steps']}, kl_ref={ref_hf_path})")
'@

    $specGenPath = "$specDir\_gen_rest_em_spec.py"
    [System.IO.File]::WriteAllText($specGenPath, $specGenPy, (New-Object System.Text.UTF8Encoding($false)))
    $dryFlag = if ($DryRun) { "1" } else { "0" }
    & .\.venv\Scripts\python.exe $specGenPath $specDir $cfgPath $RefHfPath $Tag $gitCommit $dryFlag
    if ($LASTEXITCODE -ne 0) { throw "EXP-L-REST01 SFT proxy spec generation failed (rc=$LASTEXITCODE)" }

    if ($DryRun) {
        Write-Output "[$Sess] -DryRun complete. Spec staged in $specDir\run_spec_rest_em_sft_2k.json; Colab VM NOT touched."
        return
    }

    # Gate 0 must pass before provisioning any Colab GPU
    Invoke-VerifyGate0

    $ErrorActionPreference = "Continue"
    if ($ReuseExistingSession) {
        Write-Output "[$Sess] Hot-swapping live Colab VM '$Sess' via restart-kernel (zero 503 wait)..."
        & .\.venv\Scripts\colab.exe restart-kernel -s $Sess
        if ($LASTEXITCODE -ne 0) { throw "colab restart-kernel -s $Sess failed (rc=$LASTEXITCODE)" }
        Start-Sleep -Seconds 5
    } else {
        # Strictly H100 -> A100 ONLY (ZERO L4 fallback!)
        $env:COLAB_CLI_ASSIGN_RETRIES = "0"
        $created = $false
        for ($round = 1; $round -le 30; $round++) {
            foreach ($gpu in @("H100", "A100")) {
                Write-Output "[$Sess] Round $round/30: Attempting Colab GPU=$gpu for $Sess..."
                & .\.venv\Scripts\colab.exe new -s $Sess --gpu $gpu
                if ($LASTEXITCODE -eq 0) {
                    Write-Output "[$Sess] Provisioned $gpu for $Sess!"
                    $created = $true
                    break
                }
                Start-Sleep -Seconds 5
            }
            if ($created) { break }
            Write-Output "[$Sess] Transient 503 on H100/A100; waiting 60s before retry..."
            Start-Sleep -Seconds 60
        }
        if (-not $created) {
            throw "Failed to provision H100/A100 for $Sess after 30 rounds"
        }
    }

    $remoteScript = "experiments\2026-12-05T00-05-iter25-s2-v4-font10x\colab_remote_iter25.py"
    try {
        & .\.venv\Scripts\colab.exe upload -s $Sess "$specDir\run_spec_rest_em_sft_2k.json" /content/run_spec_iter25.json
        if ($LASTEXITCODE -ne 0) { throw "upload run_spec_rest_em_sft_2k.json failed (rc=$LASTEXITCODE)" }
        & .\.venv\Scripts\colab.exe upload -s $Sess "$env:USERPROFILE\.cache\huggingface\token" /tmp/.hf_token
        if ($LASTEXITCODE -ne 0) { throw "upload .hf_token failed (rc=$LASTEXITCODE)" }

        Write-Output "[$Sess] === Launching EXP-L-REST01 2k KL-Locked SFT Proxy (-> HF checkpoints/$Tag/) ==="
        & .\.venv\Scripts\colab.exe exec -s $Sess --timeout 0 -f $remoteScript
        $rc = $LASTEXITCODE
        Write-Output "[$Sess] Remote SFT proxy exited with rc=$rc"
        if ($rc -ne 0) { exit $rc }
    } finally {
        & .\.venv\Scripts\colab.exe stop -s $Sess
    }
}

function Invoke-RlvrBurst {
    Write-Output "[EXP-L-REST01][2] Gate-1-gated Fresh 400-step RLVR Burst Outline:"
    Write-Output "  Prerequisite : Gate 1 PASS on NorthStar v0.3 + suite31_hw (NS>=+1.0 OR HWM>=+1.5 OR CFR_HWM<=-5pp, 24/24 NC)."
    Write-Output "  Launch Pattern: Reuse experiments\2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k\launch_exp_l5b_hotswap.ps1 with:"
    Write-Output "    -InitHfPath checkpoints/iter26_rest_em_s2/milestones/step_006000_ema.pt -Tag $($cfg.rlvr_burst_400.tag)"
    Write-Output "  (Or upgrade to promoted EXP-L6-DAPO / DensePRM / MVSC / ADC runner once verified.)"
}

switch ($Stage) {
    "HarvestLocal"  { Invoke-HarvestLocal }
    "HarvestKaggle" { Invoke-HarvestKaggle }
    "VerifyGate0"   { Invoke-VerifyGate0 }
    "SftProxy"      { Invoke-SftProxy }
    "RlvrBurst"     { Invoke-RlvrBurst }
    "All" {
        Invoke-HarvestLocal
        Invoke-HarvestKaggle
        Invoke-VerifyGate0
        Invoke-SftProxy
    }
}
