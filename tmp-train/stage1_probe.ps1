# Train probe stage 1: ingest metrics on stratified degraded + clean sample.
$ING = "converter/ingest-cleanup/target/release/ingest-cleanup.exe"
$degAll = Get-ChildItem data-gen/score-corpus/big500-degraded10/*.jpg | Sort-Object Name
$cleanAll = Get-ChildItem data-gen/score-corpus/big500-renders/*.png | Sort-Object Name
# Stratified: every 127th degraded (~200), every 85th clean (~30)
$degSample = @()
for ($i = 0; $i -lt $degAll.Count; $i += 127) { $degSample += $degAll[$i] }
$cleanSample = @()
for ($i = 0; $i -lt $cleanAll.Count; $i += 85) { $cleanSample += $cleanAll[$i] }
Write-Output "degSample=$($degSample.Count) cleanSample=$($cleanSample.Count)"
New-Item -ItemType Directory -Force tmp-train/metrics | Out-Null
$rows = @()
function ProbeOne($path, $kind) {
  $tmp = "tmp-train/metrics/probe_tmp.png"
  $out = & $ING --input $path.FullName --output $tmp --force --no-deskew 2>&1 | Out-String
  $blur = -1; $hot = -1; $med = -1; $ink = -1; $thr = -1
  if ($out -match 'variance ([\d\.]+)') { $blur = [double]$Matches[1] }
  if ($out -match 'hot fraction ([\d\.]+)') { $hot = [double]$Matches[1] }
  if ($out -match 'page median ([\d\.]+)') { $med = [double]$Matches[1] }
  if ($out -match 'ink ([\d\.]+)') { $ink = [double]$Matches[1] }
  if ($out -match 'threshold (\d+)') { $thr = [int]$Matches[1] }
  return [pscustomobject]@{ file=$path.Name; kind=$kind; blur=$blur; hot=$hot; median=$med; ink=$ink; otsu=$thr }
}
foreach ($f in $degSample) { $rows += ProbeOne $f "degraded" }
foreach ($f in $cleanSample) { $rows += ProbeOne $f "clean" }
$rows | Export-Csv tmp-train/metrics/ingest_sample.csv -NoTypeInformation
$rows | Format-Table file,kind,blur,hot,median,ink,otsu -AutoSize | Out-String | Write-Output
