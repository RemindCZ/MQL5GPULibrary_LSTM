# Populate the extracted RemindNN-CUDA directory from the local CUDA 13 Toolkit.
# No registry, PATH, terminal profile or network changes.
[CmdletBinding(SupportsShouldProcess=$true)]
param([string]$Toolkit = $env:CUDA_PATH)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath "$PSScriptRoot\RemindNN.Device.dll" -PathType Leaf)) {
    throw 'Run this script from the extracted RemindNN-CUDA folder.'
}
if (-not $Toolkit) { throw 'Supply -Toolkit with the installed CUDA 13 Toolkit directory.' }
$files = foreach ($name in 'cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll','curand64_10.dll') {
    $source = Join-Path $Toolkit "bin\x64\$name"
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { $source = Join-Path $Toolkit "bin\$name" }
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing $name in CUDA 13 Toolkit." }
    $target = Join-Path $PSScriptRoot $name
    $digest = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    if (Test-Path -LiteralPath $target) {
        if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash -ne $digest) {
            throw "Different $name already exists. Extract the add-on into a new folder."
        }
        Write-Verbose "Already verified $name"
        continue
    }
    [pscustomobject]@{Source=$source;Target=$target;Hash=$digest}
}
foreach ($item in $files) {
    if ($PSCmdlet.ShouldProcess($item.Target,'Copy local CUDA dependency')) {
        [IO.File]::Copy($item.Source,$item.Target,$false)
        if ((Get-FileHash -LiteralPath $item.Target -Algorithm SHA256).Hash -ne $item.Hash) {
            throw "Verification failed for $($item.Target)"
        }
        Write-Output "Verified $($item.Target)"
    }
}
