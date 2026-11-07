# Validation on held-out degraded10 (10 phone photos, scores sample01-04).
$ING = "converter/ingest-cleanup/target/release/ingest-cleanup.exe"
$LAY = "converter/layout-staff/target/release/layout-staff.exe"
$SYM = "converter/symbol-detect/target/release/symbol-detect.exe"
$held = Get-ChildItem data-gen/score-corpus/degraded10/*_degraded.jpg | Sort-Object Name
Write-Output "held-out: $($held.Count) files"
New-Item -ItemType Directory -Force tmp-train/val/def_ing | Out-Null
New-Item -ItemType Directory -Force tmp-train/val/tun_ing | Out-Null
$defPass = 0; $tunPass = 0
foreach ($f in $held) {
  $d = "tmp-train/val/def_ing/$($f.BaseName).png"
  $o1 = & $ING --input $f.FullName --output $d 2>&1 | Out-String
  if ($LASTEXITCODE -eq 0) { $defPass++ }
  $t = "tmp-train/val/tun_ing/$($f.BaseName).png"
  $o2 = & $ING --input $f.FullName --output $t --blur-threshold 12 --glare-threshold 0.10 2>&1 | Out-String
  if ($LASTEXITCODE -eq 0) { $tunPass++ }
}
Write-Output ("ingest pass: default {0}/{1}, tuned {2}/{1}" -f $defPass, $held.Count, $tunPass)
# Layout: same cleaned inputs (tuned ingest outputs) to isolate layout effect
New-Item -ItemType Directory -Force tmp-train/val/lay_def | Out-Null
New-Item -ItemType Directory -Force tmp-train/val/lay_tun | Out-Null
& $LAY --input tmp-train/val/tun_ing --out-dir tmp-train/val/lay_def --threshold 140 --min-fill 0.3 2>&1 | Out-Null
& $LAY --input tmp-train/val/tun_ing --out-dir tmp-train/val/lay_tun --threshold 140 --min-fill 0.15 2>&1 | Out-Null
function Summ($dir) {
  $ts = 0; $tc = 0; $sy = 0; $cf = 0.0; $z = 0; $n = 0
  foreach ($j in (Get-ChildItem "$dir/*_layout.json")) {
    $o = Get-Content $j.FullName -Raw | ConvertFrom-Json
    $n++
    $ns = ($o.systems | ForEach-Object { $_.staves.Count } | Measure-Object -Sum).Sum
    if ($null -eq $ns) { $ns = 0 }
    $nc = ($o.systems | ForEach-Object { $_.staves | Where-Object { $_.complete } } | Measure-Object).Count
    $ts += $ns; $tc += $nc; $sy += $o.counts.systems
    $cs = @(); foreach ($s in $o.systems) { foreach ($st in $s.staves) { $cs += $st.confidence } }
    if ($cs.Count -gt 0) { $cf += ($cs | Measure-Object -Average).Average }
    if ($o.counts.systems -eq 0) { $z++ }
  }
  return "pages=$n staves/page={0:F1} complete/page={1:F1} systems/page={2:F1} conf={3:F3} zero_sys=$z" -f ($ts/[math]::Max($n,1)), ($tc/[math]::Max($n,1)), ($sy/[math]::Max($n,1)), ($cf/[math]::Max($n,1))
}
Write-Output ("layout default: " + (Summ "tmp-train/val/lay_def"))
Write-Output ("layout tuned  : " + (Summ "tmp-train/val/lay_tun"))
# Symbol: defaults (t128/a12) vs tuned (t128/a24) on tuned-ingest crops
& $SYM --crops-dir tmp-train/val/tun_ing --staff-map tmp-train/sym_clean_map.json --out tmp-train/val/sym_def.json --backend classical --threshold 128 --min-area 12 2>&1 | Out-Null
& $SYM --crops-dir tmp-train/val/tun_ing --staff-map tmp-train/sym_clean_map.json --out tmp-train/val/sym_tun.json --backend classical --threshold 128 --min-area 24 2>&1 | Out-Null
foreach ($tag in @("def", "tun")) {
  $g = Get-Content "tmp-train/val/sym_$tag.json" -Raw | ConvertFrom-Json
  $tot = 0; $unk = 0; $ns = @()
  foreach ($c in $g.crops) { $tot += $c.glyphs.Count; $ns += $c.glyphs.Count; foreach ($gl in $c.glyphs) { if ($gl.label -eq 'unknown') { $unk++ } } }
  $mn = ($ns | Measure-Object -Average).Average
  Write-Output ("symbol {0}: pages={1} mean_n={2:F1} unk_rate={3:F4}" -f $tag, $g.crops.Count, $mn, ([double]$unk/[math]::Max($tot,1)))
}
