<#
.SYNOPSIS
Generic local (RTX 4080 SUPER) launcher for any iter_recipe stage. Pass-through to run_local_iter.py.
Refuses to start while another training/eval holds the GPU. Never use --channels-last / cuDNN on Windows.

.EXAMPLE
.\scripts\run-iter-local.ps1 --recipe iter16a --stage s2_full --out-dir D:\tmp\iter16a_s2 --init-from D:\tmp\x.pt --dry-run
#>
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$RunArgs)
$ErrorActionPreference = 'Stop'
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { throw "Virtualenv Python not found at $Py" }
$env:PYTORCH_CUDA_ALLOC_CONF = 'expandable_segments:True'
& $Py -u (Join-Path $RepoRoot 'tmp-train\mvd\run_local_iter.py') --python $Py @RunArgs
exit $LASTEXITCODE
