# Rescore: apply the frozen gate20 scorer (score_one replica) to the 6 newly
# unblocked EMPTY dev pages x 2 domains, using existing ckpt-13000 hyps.
# Reads: spike refs (0-byte EMPTY), gate20 probe hyps + probe_rows (frozen
# decode_secs, read-only). Writes: spike/rescore/ ONLY. gate20 untouched.
param()
$ErrorActionPreference = 'Stop'
$SER = 'D:\projects\sheet-music-converter\converter\assembly-serialize\target\release\assembly-serialize.exe'
$EVAL = 'D:\projects\sheet-music-converter\converter\eval-harness\target\release\eval-harness.exe'
$SPIKE = 'D:\projects\sheet-music-converter\data-gen\score-corpus\mscore-align-spike'
$GATE = 'D:\projects\sheet-music-converter\data-gen\score-corpus\gate20'
$WORK = Join-Path $GATE 'probe-ckpt13000'
$OUT = Join-Path $SPIKE 'rescore'
$NOTES = Join-Path $OUT 'notes'
$LOG = Join-Path $OUT 'rescore.log'
New-Item -ItemType Directory -Force -Path $NOTES | Out-Null
'rescore started' | Out-File -FilePath $LOG -Encoding utf8
function Log($m) { $l = "$(Get-Date -format 'yyyy-MM-dd HH:mm:ss') $m"; Add-Content -Path $LOG -Value $l -Encoding utf8; Write-Host $l }
$prows = Get-Content -Raw (Join-Path $GATE 'probe_rows_ckpt13000.json') | ConvertFrom-Json
function FrozenRow($pid_, $dom) { return @($prows | Where-Object { $_.page -eq $pid_ -and $_.domain -eq $dom })[0] }
function RunCap($exe, $a) {
  $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
  $msg = & $exe @a 2>&1 | Out-String; $rc = $LASTEXITCODE
  $ErrorActionPreference = $prev
  return @{ rc = $rc; msg = $msg }
}
$PAGES = @('ds0198-2', 'ds0364-3', 'ds0366-3', 'ds0367-2', 'ds0372-2', 'ds0382-2')
$rows = @()
foreach ($pid_ in $PAGES) {
  foreach ($dom in @('clean', 'degraded')) {
    $suf = if ($dom -eq 'clean') { '' } else { '-degraded' }
    $row = [ordered]@{ page = $pid_; domain = $dom; has_ref = $true; ref_kind = 'EMPTY-spike' }
    $hypTxt = Join-Path $WORK "hyp\$pid_$suf-hyp-bekern.txt"
    $refTxt = Join-Path $SPIKE "refs\$pid_-bekern.txt"
    $hypNotes = Join-Path $NOTES "$pid_$suf-hyp-notes.json"
    $refNotes = Join-Path $NOTES "$pid_-ref-notes.json"
    $serPath = Join-Path $NOTES "$pid_$suf-ser.json"
    $f1Path = Join-Path $NOTES "$pid_$suf-f1.json"
    $bridge = Join-Path $OUT "bridge\$pid_$suf"
    $t0 = Get-Date
    $r0 = RunCap $SER @('bekern2musicxml', '--input', $hypTxt, '--out', $bridge, '--stem', "$pid_$suf")
    $row.bridge_rc = $r0.rc
    $f1zero = $null
    $r1 = RunCap $SER @('bekern-decode', '--input', $refTxt, '--out', $refNotes)
    if ($r1.rc -ne 0) { $f1zero = 'ref-bekern-decode-fail' }
    else {
      $r2 = RunCap $SER @('bekern-decode', '--input', $hypTxt, '--out', $hypNotes)
      $row.hyp_decode_rc = $r2.rc
      if ($r2.rc -ne 0) { $f1zero = 'hyp-bekern-decode-fail' }
      else {
        $r3 = RunCap $SER @('ser', '--reference', $refNotes, '--hypothesis', $hypNotes, '--report', $serPath)
        $row.ser_rc = $r3.rc
        $r4 = RunCap $EVAL @('strict-f1', '--reference', $refNotes, '--hypothesis', $hypNotes, '--report', $f1Path)
        $row.strict_f1_rc = $r4.rc
        if ($r4.rc -ne 0) {
          $line = ($r4.msg -split "`r?`n" | Where-Object { $_ -match 'error' } | Select-Object -First 1)
          $f1zero = "strict-f1-cli-fail: $($line.Trim())"
        }
      }
    }
    $berrs = $null; $bwarns = $null; $mscz = $false
    if ($r0.rc -eq 0) {
      $val = Get-Content -Raw (Join-Path $bridge 'validation.json') | ConvertFrom-Json
      $errs = @($val | Where-Object { $_.severity -eq 'error' })
      $warns = @($val | Where-Object { $_.severity -eq 'warning' })
      $berrs = $errs.Count; $bwarns = $warns.Count
      $row.bridge_error_codes = @($errs | ForEach-Object { "$($_.code)" } | Sort-Object -Unique)
      $mscz = Test-Path (Join-Path $bridge "$pid_$suf.mscz")
      if ($berrs -gt 0 -and $null -eq $f1zero) { $f1zero = "validation-errors:$berrs" }
    } elseif ($null -eq $f1zero) { $f1zero = 'bekern2musicxml-fail' }
    $row.scorepack_secs = [math]::Round(((Get-Date) - $t0).TotalSeconds, 3)
    $row.bridge_errors = $berrs; $row.bridge_warnings = $bwarns; $row.mscz_packed = $mscz
    $f1rep = $null; $serrep = $null
    if (Test-Path $f1Path) { $f1rep = Get-Content -Raw $f1Path | ConvertFrom-Json }
    if (Test-Path $serPath) { $serrep = Get-Content -Raw $serPath | ConvertFrom-Json }
    $row.f1_raw = if ($f1rep) { $f1rep.f1 } else { $null }
    $row.matches = if ($f1rep) { $f1rep.matches } else { $null }
    $row.ref_len = if ($f1rep) { $f1rep.ref_len } else { $null }
    $row.hyp_len = if ($f1rep) { $f1rep.hyp_len } else { $null }
    $row.ser = if ($serrep) { $serrep.ser } else { $null }
    $row.f1_zeroed = ($null -ne $f1zero)
    $row.f1_zero_reason = $f1zero
    $row.f1 = if ($null -ne $f1zero) { 0.0 } elseif ($f1rep) { $f1rep.f1 } else { $null }
    $row.proxy_fixes = if ($f1rep) { ($f1rep.ref_len - $f1rep.matches) + ($f1rep.hyp_len - $f1rep.matches) } else { $null }
    $fr = FrozenRow $pid_ $dom
    $row.decode_secs = $fr.decode_secs; $row.decode_ntokens = $fr.decode_ntokens
    $row.secs_per_page = [math]::Round($fr.decode_secs + $row.scorepack_secs, 3)
    $rows += $row
    Log "$pid_ $dom f1=$($row.f1) zero=[$f1zero] ser=$($row.ser) proxy=$($row.proxy_fixes) sec=$($row.secs_per_page)"
  }
}
$rows | ConvertTo-Json -Depth 6 | Out-File (Join-Path $OUT 'rescore-rows.json') -Encoding utf8
Log "done: $($rows.Count) rows"
