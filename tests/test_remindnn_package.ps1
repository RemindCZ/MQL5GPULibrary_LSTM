# Tests a locally generated release in a fresh directory, without a trading terminal.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ReleaseDirectory,
    [Parameter(Mandatory=$true)][string]$WorkDirectory,
    [string]$Toolkit
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$release = (Resolve-Path -LiteralPath $ReleaseDirectory).Path
$work = [IO.Path]::GetFullPath($WorkDirectory)
if (Test-Path -LiteralPath $work) { throw 'Use an empty new test location.' }
$cpu = Join-Path $work 'Windows x64'
$addon = Join-Path $work 'CUDA 13'
function Assert-ReleaseFiles([string]$Folder, [switch]$ArchiveList) {
    $expected = @{}
    foreach ($line in Get-Content -LiteralPath "$Folder\SHA256SUMS.txt") {
        if ($line -notmatch '^([a-f0-9]{64})  ([a-z0-9_./-]+)$') { throw 'Invalid checksum entry.' }
        $digest = $Matches[1]
        $name = $Matches[2]
        if ($name.StartsWith('/') -or $name.Contains('..') -or $expected.ContainsKey($name)) { throw "Invalid path $name" }
        $expected[$name] = $true
        if ((Get-FileHash -LiteralPath (Join-Path $Folder $name) -Algorithm SHA256).Hash -ne $digest) {
            throw "Hash mismatch for $name"
        }
    }
    $count = @(Get-ChildItem -LiteralPath $Folder -File -Recurse:(!$ArchiveList)).Count
    if ($expected.Count -lt 1 -or $count -ne $expected.Count+1) { throw 'Unexpected package contents.' }
}
function Test-RemindWorker([string]$Device) {
    $log = & "$cpu\RemindNNWorker.exe" "$cpu\examples\remindnn\Demo-H1.csv" "$work\$Device.v4" $Device fit 8
    if ($LASTEXITCODE -or -not ($log -match 'bars=1000 train=583 validation=183')) { throw "Training failed on $Device." }
    $result = [regex]::Match(($log -join ' '),'test_rows=183 model_mse=([0-9.]+) zero_return_mse=([0-9.]+)')
    if (-not $result.Success) { throw "Missing test metrics on $Device." }
    $model = [double]::Parse($result.Groups[1].Value,[Globalization.CultureInfo]::InvariantCulture)
    $base = [double]::Parse($result.Groups[2].Value,[Globalization.CultureInfo]::InvariantCulture)
    if ([Math]::Abs($base-0.4081266222) -gt 1e-8 -or $model -le 0 -or $model -ge $base) {
        throw 'Unexpected errors on the synthetic fixture.'
    }
    if ($Device -eq 'cpu' -and [Math]::Abs($model-0.3263136746) -gt 1e-5) { throw 'CPU fixture drift.' }
    if ((Get-Content "$work\$Device.v4" -TotalCount 1) -ne 'SEQMODEL_V4') { throw 'Missing V4 checkpoint.' }
    "$Device $($result.Value)"
}
Assert-ReleaseFiles $release -ArchiveList
[IO.Compression.ZipFile]::ExtractToDirectory("$release\RemindNN-1.0.0-win64.zip",$cpu)
Assert-ReleaseFiles $cpu
if ((Get-FileHash "$cpu\RemindNN.dll").Hash -ne (Get-FileHash "$cpu\MQL5\Libraries\RemindNN.dll").Hash) {
    throw 'The desktop and MT5 runtime files differ.'
}
foreach ($name in 'RemindNNPanel.exe','RemindNN.en.ini','RemindNN.cs.ini','Demo-CS.cmd','Demo-EN.cmd',
    'MQL5\Scripts\RemindNN_Train.ex5','MQL5\Indicators\RemindNN_Price.ex5','START.txt') {
    if (-not (Test-Path -LiteralPath (Join-Path $cpu $name) -PathType Leaf)) { throw "Missing $name" }
}
Test-RemindWorker cpu
if (Test-Path "$release\RemindNN-1.0.0-CUDA13-sm86.zip") {
    [IO.Compression.ZipFile]::ExtractToDirectory("$release\RemindNN-1.0.0-CUDA13-sm86.zip",$addon)
    Assert-ReleaseFiles $addon
    if ($Toolkit) {
        Copy-Item -LiteralPath "$addon\RemindNN-CUDA" -Destination $cpu -Recurse
        $script = Join-Path $cpu 'RemindNN-CUDA\Prepare-CUDA.ps1'
        & $script -Toolkit $Toolkit
        & $script -Toolkit $Toolkit
        Test-RemindWorker cuda
    }
} elseif ($Toolkit) { throw 'CUDA test requested but add-on is missing.' }
