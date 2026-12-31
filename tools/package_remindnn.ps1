# Windows x64 release. Sources come from this checkout, all PE files from a tested build.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$BuildDirectory,
    [Parameter(Mandatory=$true)][string]$Lazarus,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$CudaModule
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$build = (Resolve-Path -LiteralPath $BuildDirectory).Path
$out = [IO.Path]::GetFullPath($OutputDirectory)
if (Test-Path -LiteralPath $out) { throw 'Choose a new release directory.' }
$base = 'RemindNN-1.0.0'
$cpu = Join-Path $out "$base-win64"
$gpu = Join-Path $out "$base-CUDA13-sm86"
$fpc = Get-ChildItem "$Lazarus\fpc\*\bin\x86_64-win64\ppcx64.exe" |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $fpc) { throw 'Cannot locate the Lazarus Win64 FPC installation.' }
$rtl = Join-Path (Split-Path (Split-Path $fpc.DirectoryName -Parent) -Parent) 'source\rtl'

function Copy-ReleaseFile([string]$Source,[string]$Folder,[string]$Name) {
    $target = Join-Path $Folder $Name
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $target))
    if (Test-Path -LiteralPath $target) { throw "Duplicate package file $Name" }
    if ($Name -match '\.(dll|lib|ex5|exe)$') {
        $bytes = [IO.File]::ReadAllBytes($Source)
        foreach ($enc in [Text.Encoding]::ASCII,[Text.Encoding]::Unicode) {
            if ($enc.GetString($bytes) -match '(?i)[a-z]:[\\/]users[\\/]|\.pdb\b|github_pat_|ghp_|BEGIN [A-Z ]*PRIVATE KEY') {
                throw "Inspect $Name before distribution"
            }
        }
    }
    Copy-Item -LiteralPath $Source -Destination $target
}
function Write-ReleaseZip([string]$Folder) {
    $manifest = Get-ChildItem -LiteralPath $Folder -File -Recurse | Sort-Object FullName | ForEach-Object {
        $name = $_.FullName.Substring($Folder.Length+1).Replace('\','/')
        "$((Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant())  $name"
    }
    $manifest | Set-Content -LiteralPath "$Folder\SHA256SUMS.txt" -Encoding ascii
    [IO.Compression.ZipFile]::CreateFromDirectory($Folder,"$Folder.zip",[IO.Compression.CompressionLevel]::Optimal,$false)
    "$((Get-FileHash -LiteralPath "$Folder.zip" -Algorithm SHA256).Hash.ToLowerInvariant())  $(Split-Path $Folder -Leaf).zip"
}
Add-Type -AssemblyName System.IO.Compression.FileSystem
foreach ($item in 'RemindNN.dll','RemindNN.lib','RemindNNPanel.exe','RemindNNWorker.exe',
                    'MQL5\Scripts\RemindNN_Train.ex5','MQL5\Indicators\RemindNN_Price.ex5') {
    Copy-ReleaseFile (Join-Path $build $item) $cpu $item
}
Copy-ReleaseFile "$build\RemindNN.dll" $cpu 'MQL5\Libraries\RemindNN.dll'
foreach ($item in 'LICENSE.txt','docs\RemindNN.en.md','docs\RemindNN.cs.md','docs\RemindNN-check.md',
    'docs\media\remindnn.svg','docs\media\demo-last64.csv','include\RemindNN.h','tests\remindnn_tests.cpp',
    'MQL5\Include\RemindNN.mqh','MQL5\Scripts\RemindNN_Train.mq5','MQL5\Indicators\RemindNN_Price.mq5',
    'examples\remindnn\RemindNN.pas','examples\remindnn\MarketRows.pas','examples\remindnn\RemindNNPanel.lpr',
    'examples\remindnn\RemindNNWorker.lpr','examples\remindnn\Demo-H1.csv') {
    Copy-ReleaseFile (Join-Path $root $item) $cpu $item
}
Copy-ReleaseFile "$root\docs\RemindNN-start.txt" $cpu 'START.txt'
foreach ($lang in 'cs','en') {
    Copy-ReleaseFile "$root\examples\remindnn\RemindNN.$lang.ini" $cpu "RemindNN.$lang.ini"
    $opt = if ($lang -eq 'en') { ' -en' } else { '' }
    $line = 'start "" "%~dp0RemindNNPanel.exe" "%~dp0examples\remindnn\Demo-H1.csv" -max -run' + $opt
    @('@echo off',$line) | Set-Content -LiteralPath "$cpu\Demo-$($lang.ToUpperInvariant()).cmd" -Encoding ascii
}
foreach ($item in 'COPYING.LGPL.txt','COPYING.modifiedLGPL.txt') {
    Copy-ReleaseFile "$Lazarus\$item" $cpu "licenses\Lazarus\$item"
}
foreach ($item in 'COPYING.FPC','COPYING.txt') {
    Copy-ReleaseFile "$rtl\$item" $cpu "licenses\FreePascal\$item"
}
$checks = @(Write-ReleaseZip $cpu)
if ($CudaModule) {
    $device = (Resolve-Path -LiteralPath $CudaModule).Path
    Copy-ReleaseFile $device $gpu 'RemindNN-CUDA\RemindNN.Device.dll'
    Copy-ReleaseFile "$root\tools\prepare_remindnn_cuda.ps1" $gpu 'RemindNN-CUDA\Prepare-CUDA.ps1'
    Copy-ReleaseFile "$root\docs\RemindNN-cuda.txt" $gpu 'CUDA.txt'
    Copy-ReleaseFile "$root\LICENSE.txt" $gpu 'LICENSE.txt'
    $checks += Write-ReleaseZip $gpu
}
$checks | Set-Content -LiteralPath "$out\SHA256SUMS.txt" -Encoding ascii
$checks
