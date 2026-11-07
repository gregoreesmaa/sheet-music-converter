# Re-train stage 1: ingest gates, fresh larger sample, current-default binary.
# Interleaved offsets (64/37) avoid reusing the first-round sample.
$ING = "converter/ingest-cleanup/target/release/ingest-cleanup.exe"
$degAll = Get-ChildItem data-gen/score-corpus/big500-degraded10/*.jpg | Sort-Object Name
$cleanAll = Get-ChildItem data-gen/score-corpus/big500-renders/*.png | Sort-Object Name
$degSample = @()
for ($i = 32; $i -lt $degAll.Count; $i += 64) { $degSample += $degAll[$i] }
$cleanSample = @()
for ($i = 17; $i -lt $cleanAll.Count; $i += 37) { $cleanSample += $cleanAll[$i] }
Write-Output "degSample=$($degSample.Count) cleanSample=$($cleanSample.Count)"
$rows = @()
function ProbeOne($path, $kind) {
  $tmp = "tmp-train/metrics/retrain_probe_tmp.png"
  $out = & $ING --input $path.FullName --output $tmp --force --no-deskew 2>&1 | Out-String
  $blur = -1; $hot = -1; $med = -1; $ink = -1
  if ($out -match 'variance ([\d\.]+)') { $blur = [double]$Matches[1] }
  if ($out -match 'hot fraction ([\d\.]+)') { $hot = [double]$Matches[1] }
  if ($out -match 'page median ([\d\.]+)') { $med = [double]$Matches[1] }
  if ($out -match 'ink ([\d\.]+)') { $ink = [double]$Matches[1] }
  return [pscustomobject]@{ file=$path.Name; kind=$kind; blur=$blur; hot=$hot; median=$med; ink=$ink }
}
foreach ($f in $degSample) { $rows += ProbeOne $f "degraded" }
foreach ($f in $cleanSample) { $rows += ProbeOne $f "clean" }
$rows | Export-Csv tmp-train/metrics/ingest_retrain.csv -NoTypeInformation
$deg = $rows | Where-Object { $_.kind -eq 'degraded' }
$cln = $rows | Where-Object { $_.kind -eq 'clean' }
function pct($sorted, $p) { $sorted[[int]($p*($sorted.Count-1))] }
$b = $deg.blur | ForEach-Object {[double]$_} | Sort-Object
Write-Output ("degraded blur n={0} min={1:F1} p5={2:F1} med={3:F1} p95={4:F1} max={5:F1}" -f $b.Count,$b[0],(pct $b 0.05),(pct $b 0.5),(pct $b 0.95),$b[$b.Count-1])
$b2 = $cln.blur | ForEach-Object {[double]$_} | Sort-Object
Write-Output ("clean blur n={0} min={1:F1}" -f $b2.Count,$b2[0])
$h = $deg.hot | ForEach-Object {[double]$_} | Sort-Object
Write-Output ("degraded hot max={0:F4} p95={1:F4}" -f $h[$h.Count-1],(pct $h 0.95))
foreach ($t in @(12, 15)) { $r=($deg | Where-Object {[double]$_.blur -lt $t}).Count; Write-Output ("blur_threshold {0}: reject {1}/{2}" -f $t,$r,$deg.Count) }
foreach ($t in @(0.10, 0.12)) { $r=($deg | Where-Object {[double]$_.hot -gt $t}).Count; Write-Output ("glare {0}: over {1}/{2}" -f $t,$r,$deg.Count) }
