# Bulk ref-derivation run: MuseScore-native page-anchored splits for the
# remaining DEV-probe blocked song pages (frozen spike protocol).
# Writes ONLY to the spike dir; gate20/big500/renders are read-only.
# Protocol per page: --page N export -> musicxml -> strip new-page ->
# bekern --page 1; EMPTY triple condition; one retry per MuseScore launch;
# linger-check before every launch; never QT_QPA_PLATFORM=offscreen.
param()
$ErrorActionPreference = 'Stop'
$MS = 'C:\Program Files\MuseScore 4\bin\MuseScore4.exe'
$SER = 'D:\projects\sheet-music-converter\converter\assembly-serialize\target\release\assembly-serialize.exe'
$SPIKE = 'D:\projects\sheet-music-converter\data-gen\score-corpus\mscore-align-spike'
$BIG500 = 'D:\projects\sheet-music-converter\data-gen\score-corpus\big500'
$GT = 'D:\projects\sheet-music-converter\data-gen\score-corpus\gate20\ground-truth'
$LOG = Join-Path $SPIKE 'bulk-run.log'
$RUNSTART = Get-Date
'bulk run started' | Out-File -FilePath $LOG -Encoding utf8
function Log($m) {
  $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"
  Add-Content -Path $LOG -Value $line -Encoding utf8
  Write-Host $line
}
function Test-Linger {
  $p = Get-Process -Name 'MuseScore4' -ErrorAction SilentlyContinue
  if ($null -eq $p) { return $true }
  Log "linger-check: MuseScore4 present (PID $($p.Id)), waiting 5s"
  Start-Sleep -Seconds 5
  $p2 = Get-Process -Name 'MuseScore4' -ErrorAction SilentlyContinue
  if ($null -eq $p2) { return $true }
  if ($p2.StartTime -gt $RUNSTART) {
    Log "linger-check: killing stale own PID $($p2.Id)"
    Stop-Process -InputObject $p2 -Force
    Start-Sleep -Seconds 2
    return ($null -eq (Get-Process -Name 'MuseScore4' -ErrorAction SilentlyContinue))
  }
  Log 'linger-check: FOREIGN MuseScore4 process, refusing to kill'
  return $false
}
function Invoke-MS($ArgList, $ExpectPath, $Label) {
  $oldTemp, $oldTmp = $env:TEMP, $env:TMP
  $attempt = 0
  $ok = $false; $msg = ''; $secs = 0
  while ($attempt -lt 2 -and -not $ok) {
    $attempt += 1
    if (-not (Test-Linger)) { $msg = 'foreign-linger-abort'; break }
    $shard = Join-Path $oldTemp ("bulk-ms-{0}" -f ([Guid]::NewGuid().ToString('N')))
    New-Item -ItemType Directory -Force -Path $shard | Out-Null
    $env:TEMP = $shard; $env:TMP = $shard
    if (Test-Path Env:\QT_QPA_PLATFORM) { Remove-Item Env:\QT_QPA_PLATFORM }
    try {
      $t0 = Get-Date
      $pr = Start-Process -FilePath $MS -ArgumentList $ArgList -NoNewWindow -PassThru
      $exited = $pr.WaitForExit(120000)
      $secs = ((Get-Date) - $t0).TotalSeconds
      if (-not $exited) {
        Log "$Label attempt $attempt TIMEOUT 120s, killing PID $($pr.Id)"
        Stop-Process -InputObject $pr -Force -ErrorAction SilentlyContinue
        $msg = 'timeout'
      } else {
        $code = try { $pr.ExitCode } catch { 'unreadable' }
        $have = (Test-Path $ExpectPath) -and ((Get-Item $ExpectPath).Length -gt 0)
        $msg = "exit=[$code] artifact=$have"
        # NOTE: MuseScore4 (GUI-subsystem binary) exits with an unreadable
        # exit code under Start-Process (observed: empty even on success), so a
        # present non-empty artifact counts as success; retry covers real fails.
        # Corrupt artifacts cannot slip through: the analysis step unzips every
        # .mscz and bekern parses every .musicxml (failures are recorded, never
        # fabricated into refs).
        if ($have) { $ok = $true }
      }
    } catch { $msg = "exception: $($_.Exception.Message)" }
    finally {
      $env:TEMP = $oldTemp; $env:TMP = $oldTmp
      Remove-Item -Recurse -Force $shard -ErrorAction SilentlyContinue
      Start-Sleep -Seconds 1
      $left = Get-Process -Name 'MuseScore4' -ErrorAction SilentlyContinue
      if ($null -ne $left -and $left.StartTime -gt $RUNSTART) {
        Stop-Process -InputObject $left -Force -ErrorAction SilentlyContinue
      }
    }
    if (-not $ok) { Log "$Label attempt $attempt FAILED ($msg), retrying"; Start-Sleep -Seconds 2 }
  }
  return @{ ok = $ok; msg = $msg; secs = [math]::Round($secs, 1); attempts = $attempt }
}
function Get-Part1Measures($XmlText) {
  $i0 = $XmlText.IndexOf('<part ')
  if ($i0 -lt 0) { return -1 }
  $i1 = $XmlText.IndexOf('</part>', $i0)
  if ($i1 -lt 0) { return -1 }
  return ([regex]::Matches($XmlText.Substring($i0, $i1 - $i0), '<measure ').Count)
}
function Get-MscxMeasures($MsczPath) {
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ("mszx-{0}" -f ([Guid]::NewGuid().ToString('N')))
  New-Item -ItemType Directory -Force -Path $tmp | Out-Null
  try {
    $zip = Join-Path $tmp 's.zip'
    Copy-Item $MsczPath $zip
    Expand-Archive -Path $zip -DestinationPath (Join-Path $tmp 'x')
    $f = Get-ChildItem -Path (Join-Path $tmp 'x') -Filter '*.mscx' -Recurse | Select-Object -First 1
    if ($null -eq $f) { return @{ measures = -1; vbox = -1 } }
    $txt = Get-Content -Raw -Path $f.FullName
    return @{
      measures = ([regex]::Matches($txt, '<Measure[\s>]').Count)
      vbox     = ([regex]::Matches($txt, '<VBox').Count)
    }
  } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
}
function Get-BarsTokens($RefPath) {
  $toks = (Get-Content -Raw -Path $RefPath) -split '\s+' | Where-Object { $_ -ne '' }
  $bars = @($toks | Where-Object { $_ -eq 'bar' }).Count
  if ($toks[-1] -ne 'bar') { $bars += 1 }
  return @{ bars = $bars; tokens = $toks.Count }
}
$PLAN = @(
  @{ score = 'ds0091'; pages = @(2, 4, 6) },
  @{ score = 'ds0324'; pages = @(2, 3, 4, 5, 6, 8) },
  @{ score = 'ds0364'; pages = @(1, 2) },
  @{ score = 'ds0366'; pages = @(1, 2) },
  @{ score = 'ds0382'; pages = @(1) }
)
$results = @()
foreach ($job in $PLAN) {
  $score = $job.score
  foreach ($n in $job.pages) {
    $id = "$score-p$n"
    $rec = [ordered]@{ page = $id; score = $score; render_page = $n }
    $mscz = Join-Path $SPIKE "$id.mscz"
    $r = Invoke-MS @('--page', "$n", '-o', $mscz, (Join-Path $BIG500 "$score.mscx")) $mscz "export $id"
    $rec.export = $r
    if (-not $r.ok) { $rec.disposition = 'export-fail'; $results += $rec; Log "$id EXPORT-FAIL"; continue }
    $xml = Join-Path $SPIKE "xml\$id.musicxml"
    $r2 = Invoke-MS @('-o', $xml, $mscz) $xml "convert $id"
    $rec.convert = $r2
    if (-not $r2.ok) { $rec.disposition = 'convert-fail'; $results += $rec; Log "$id CONVERT-FAIL"; continue }
    try { $mm = Get-MscxMeasures $mscz } catch { $rec.disposition = 'analysis-fail'; $rec.analysis_msg = $_.Exception.Message; $results += $rec; Log "$id ANALYSIS-FAIL"; continue }
    $xt = Get-Content -Raw -Path $xml
    $rec.split_mscx_measures = $mm.measures
    $rec.split_musicxml_measures = Get-Part1Measures $xt
    $rec.vbox_frames = $mm.vbox
    if ($mm.measures -eq 0 -and $rec.split_musicxml_measures -eq 0) {
      $rec.disposition = 'empty-candidate'
      $results += $rec; Log "$id EMPTY-CANDIDATE (vbox=$($mm.vbox))"
      continue
    }
    $stripped = Join-Path $SPIKE "xml-stripped\$id.musicxml"
    $hadNewPage = $xt.Contains(' new-page="yes"')
    $xt2 = $xt -replace ' new-page="yes"', ''
    [IO.File]::WriteAllText($stripped, $xt2, (New-Object Text.UTF8Encoding $false))
    $rec.strip_newpage_present = $hadNewPage
    $stem = $id
    $out1 = Join-Path ([IO.Path]::GetTempPath()) ("bk-{0}" -f ([Guid]::NewGuid().ToString('N')))
    New-Item -ItemType Directory -Force -Path $out1 | Out-Null
    $prevEA = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $bmsg = & $SER bekern --input $stripped --out (Join-Path $SPIKE 'refs') --page 1 --stem $stem 2>&1 | Out-String
    $brc = $LASTEXITCODE
    $ErrorActionPreference = $prevEA
    $ref = Join-Path $SPIKE "refs\$stem-bekern.txt"
    if ($brc -eq 0 -and (Test-Path $ref)) {
      $bt = Get-BarsTokens $ref
      $rec.bekern_bars = $bt.bars; $rec.bekern_tokens = $bt.tokens
      $rec.disposition = 'ref'
      $prevEA2 = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
      $bu = & $SER bekern --input $xml --out $out1 --page 1 --stem $stem 2>&1 | Out-String
      $ErrorActionPreference = $prevEA2
      $h1 = (Get-FileHash $ref).Hash
      $h2 = (Get-FileHash (Join-Path $out1 "$stem-bekern.txt")).Hash
      $rec.strip_hash_identical = ($h1 -eq $h2)
      Log "$id REF bars=$($bt.bars) tokens=$($bt.tokens) strip-identical=$($h1 -eq $h2)"
    } else {
      $rec.bekern_msg = ($bmsg.Trim() -split "`r?`n" | Select-Object -Last 1)
      if ($bmsg -match 'untypeable rest gap ([0-9.]+) at measure (\d+)') {
        $rec.disposition = 'noref-encoding-blocked'
        $rec.gap = $Matches[1]; $rec.gap_measure = $Matches[2]
      } else { $rec.disposition = 'bekern-fail' }
      Remove-Item -Force $stripped -ErrorAction SilentlyContinue
      Log "$id $($rec.disposition): $($rec.bekern_msg)"
    }
    Remove-Item -Recurse -Force $out1 -ErrorAction SilentlyContinue
    $results += $rec
  }
}
$results | ConvertTo-Json -Depth 6 | Out-File -FilePath (Join-Path $SPIKE 'bulk-run-results.json') -Encoding utf8
Log "done: $($results.Count) pages"
