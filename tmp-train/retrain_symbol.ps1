# Re-train stage 3: symbol grid on FRESH pages x variants, finer areas.
$ING = "converter/ingest-cleanup/target/release/ingest-cleanup.exe"
$SYM = "converter/symbol-detect/target/release/symbol-detect.exe"
$pages = @("ds0050-1", "ds0150-2", "ds0250-3", "ds0350-1", "ds0450-4", "ds0080-2")
$variants = @("d1", "d4", "d7", "d9")
New-Item -ItemType Directory -Force tmp-train/resym_clean | Out-Null
$degAll = Get-ChildItem data-gen/score-corpus/big500-degraded10/*.jpg | Sort-Object Name
$chosen = @()
foreach ($p in $pages) {
  foreach ($v in $variants) {
    $nm = "${p}_${v}.jpg"
    $f = $degAll | Where-Object { $_.Name -eq $nm } | Select-Object -First 1
    if ($null -eq $f) { $f = $degAll | Where-Object { $_.Name -like "${p}_*" } | Select-Object -First 1 }
    if ($null -ne $f -and ($chosen.Name -notcontains $f.Name)) { $chosen += $f }
  }
}
Write-Output "chosen files: $($chosen.Count)"
foreach ($f in $chosen) {
  $tmp = "tmp-train/resym_clean/$($f.BaseName).png"
  if (-not (Test-Path $tmp)) { & $ING --input $f.FullName --output $tmp --force 2>&1 | Out-Null }
}
function PageEstimate($page) {
  if ($page -match '^(ds\d+)-\d+$') {
    $j = "data-gen/score-corpus/big500-renders/$($Matches[1]).json"
    if (Test-Path $j) { $o = Get-Content $j -Raw | ConvertFrom-Json; if ($o.pages.Count -gt 0) { return [double]$o.note_count / $o.pages.Count } }
  }
  return $null
}
$ests = @{}
foreach ($p in ($chosen | ForEach-Object { ($_.BaseName -split '_')[0] } | Select-Object -Unique)) { $ests[$p] = PageEstimate $p }
$ests.GetEnumerator() | Sort-Object Name | ForEach-Object { Write-Output ("est {0} = {1}" -f $_.Key, $_.Value) }
$results = @()
foreach ($ma in @(16, 24, 32)) {
  $out = "tmp-train/resym_grid_a${ma}.json"
  & $SYM --crops-dir tmp-train/resym_clean --staff-map tmp-train/sym_clean_map.json --out $out --backend classical --threshold 128 --min-area $ma 2>&1 | Out-Null
  $g = Get-Content $out -Raw | ConvertFrom-Json
  $byPage = @{}; $unk = 0; $tot = 0
  foreach ($c in $g.crops) {
    $page = ($c.crop_id -split '_')[0]
    if (-not $byPage.ContainsKey($page)) { $byPage[$page] = @() }
    $byPage[$page] += $c.glyphs.Count; $tot += $c.glyphs.Count
    foreach ($gl in $c.glyphs) { if ($gl.label -eq 'unknown') { $unk++ } }
  }
  $cvs = @()
  foreach ($k in $byPage.Keys) {
    $v = $byPage[$k]
    if ($v.Count -ge 2) {
      $m = ($v | Measure-Object -Average).Average
      $sd = [math]::Sqrt((($v | ForEach-Object { ($_ - $m)*($_ - $m) } | Measure-Object -Sum).Sum) / $v.Count)
      if ($m -gt 0) { $cvs += $sd / $m }
    }
  }
  $meanCV = if ($cvs.Count -gt 0) { ($cvs | Measure-Object -Average).Average } else { 9.9 }
  $xs = @(); $ys = @()
  foreach ($c in $g.crops) {
    $page = ($c.crop_id -split '_')[0]
    if ($ests.ContainsKey($page) -and $null -ne $ests[$page]) { $xs += [double]$ests[$page]; $ys += [double]$c.glyphs.Count }
  }
  $corr = 0.0
  if ($xs.Count -ge 3) {
    $mx = ($xs | Measure-Object -Average).Average; $my = ($ys | Measure-Object -Average).Average
    $num = 0.0; $dx = 0.0; $dy = 0.0
    for ($i = 0; $i -lt $xs.Count; $i++) { $num += ($xs[$i]-$mx)*($ys[$i]-$my); $dx += ($xs[$i]-$mx)*($xs[$i]-$mx); $dy += ($ys[$i]-$my)*($ys[$i]-$my) }
    if ($dx -gt 0 -and $dy -gt 0) { $corr = $num / [math]::Sqrt($dx*$dy) }
  }
  $unkRate = if ($tot -gt 0) { [double]$unk/$tot } else { 1.0 }
  $meanCount = if ($g.crops.Count -gt 0) { [double]$tot/$g.crops.Count } else { 0 }
  $pen = 0.0
  if ($meanCount -lt 150) { $pen = (150-$meanCount)/150 } elseif ($meanCount -gt 1500) { $pen = ($meanCount-1500)/1500 }
  $score = (1-$meanCV) + $corr - 2*$unkRate - $pen
  $results += [pscustomobject]@{ min_area=$ma; mean_n=[math]::Round($meanCount,1); unk_rate=[math]::Round($unkRate,4); mean_cv=[math]::Round($meanCV,4); corr=[math]::Round($corr,3); score=[math]::Round($score,3) }
}
$results | Format-Table -AutoSize | Out-String | Write-Output
$results | Export-Csv tmp-train/metrics/symbol_retrain.csv -NoTypeInformation
