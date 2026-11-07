# Stage 2: layout grid search on cleaned degraded pages.
$ING = "converter/ingest-cleanup/target/release/ingest-cleanup.exe"
$LAY = "converter/layout-staff/target/release/layout-staff.exe"
$degAll = Get-ChildItem data-gen/score-corpus/big500-degraded10/*.jpg | Sort-Object Name
$sample = @()
for ($i = 0; $i -lt $degAll.Count; $i += 1062) { $sample += $degAll[$i]; if ($sample.Count -ge 24) { break } }
Write-Output "layout sample: $($sample.Count) pages"
New-Item -ItemType Directory -Force tmp-train/layout_clean | Out-Null
New-Item -ItemType Directory -Force tmp-train/layout_out | Out-Null
# Clean with tuned gates (blur 12, glare 0.10), force to keep all
foreach ($f in $sample) {
  $stem = $f.BaseName
  $tmp = "tmp-train/layout_clean/$stem.png"
  if (-not (Test-Path $tmp)) {
    & $ING --input $f.FullName --output $tmp --force --blur-threshold 12 --glare-threshold 0.10 2>&1 | Out-Null
  }
}
$cleaned = Get-ChildItem tmp-train/layout_clean/*.png | Sort-Object Name
Write-Output "cleaned: $($cleaned.Count)"
$thresholds = @(110, 140, 170)
$fills = @(0.15, 0.22, 0.30)
$results = @()
foreach ($t in $thresholds) {
  foreach ($mf in $fills) {
    $od = "tmp-train/layout_out/t${t}_f$($mf -replace '\.','p')"
    New-Item -ItemType Directory -Force $od | Out-Null
    & $LAY --input tmp-train/layout_clean --out-dir $od --threshold $t --min-fill $mf 2>&1 | Out-Null
    $totStaves = 0; $totComplete = 0; $totSys = 0; $totConf = 0.0; $zeroSys = 0; $n = 0
    foreach ($j in (Get-ChildItem "$od/*_layout.json")) {
      $o = Get-Content $j.FullName -Raw | ConvertFrom-Json
      $n++
      $ns = ($o.systems | ForEach-Object { $_.staves.Count } | Measure-Object -Sum).Sum
      if ($null -eq $ns) { $ns = 0 }
      $nc = ($o.systems | ForEach-Object { $_.staves | Where-Object { $_.complete } } | Measure-Object).Count
      $totStaves += $ns; $totComplete += $nc; $totSys += $o.counts.systems
      $confs = @()
      foreach ($s in $o.systems) { foreach ($st in $s.staves) { $confs += $st.confidence } }
      if ($confs.Count -gt 0) { $totConf += ($confs | Measure-Object -Average).Average }
      if ($o.counts.systems -eq 0) { $zeroSys++ }
    }
    $results += [pscustomobject]@{
      threshold=$t; min_fill=$mf; pages=$n;
      mean_staves=[math]::Round($totStaves/[math]::Max($n,1),2);
      mean_complete=[math]::Round($totComplete/[math]::Max($n,1),2);
      mean_systems=[math]::Round($totSys/[math]::Max($n,1),2);
      mean_conf=[math]::Round($totConf/[math]::Max($n,1),3);
      zero_sys=$zeroSys;
      score=[math]::Round($totComplete/[math]::Max($n,1) + 0.5*($totConf/[math]::Max($n,1)) - 2*$zeroSys/[math]::Max($n,1),3)
    }
  }
}
$results | Sort-Object score -Descending | Format-Table -AutoSize | Out-String | Write-Output
$results | Export-Csv tmp-train/metrics/layout_grid.csv -NoTypeInformation
