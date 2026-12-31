# Run in the x64 Developer PowerShell for Visual Studio 2022 with Ninja on PATH.
[CmdletBinding()]
param(
    [string]$BuildDirectory,
    [switch]$Cuda,
    [string]$Architecture = 'native',
    [string]$Lazarus,
    [string]$MetaEditor
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
if (-not $BuildDirectory) {
    $BuildDirectory = Join-Path $root $(if ($Cuda) { 'build-remindnn-gpu' } else { 'build-remindnn-cpu' })
}
$build = [IO.Path]::GetFullPath($BuildDirectory)
$argsCmake = @('-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DREMINDNN_BUILD=ON','-DBUILD_TESTING=ON')
$targets = @('RemindNN','remindnn_tests')
if ($Cuda) {
    if (-not $env:CUDA_PATH) { throw 'Set CUDA_PATH to the CUDA 13 toolkit directory.' }
    $argsCmake += @('-DDN_BUILD_CUDA=ON',"-DCMAKE_CUDA_ARCHITECTURES=$Architecture")
    $targets += 'MQL5GPULibrary_LSTM'
} else {
    $argsCmake += '-DDN_BUILD_CUDA=OFF'
}
cmake -S $root -B $build @argsCmake
if ($LASTEXITCODE) { throw 'CMake configuration failed.' }
cmake --build $build --target @targets
if ($LASTEXITCODE) { throw 'Native build failed.' }
& "$build\remindnn_tests.exe"
if ($LASTEXITCODE) { throw 'CPU tests failed.' }
if ($Cuda) {
    $gpu = Join-Path $build 'RemindNN-CUDA'
    [void][IO.Directory]::CreateDirectory($gpu)
    Copy-Item -LiteralPath "$build\MQL5GPULibrary_LSTM.dll" -Destination "$gpu\RemindNN.Device.dll" -Force
    foreach ($dll in 'cudart64_13.dll','cublas64_13.dll','cublasLt64_13.dll','curand64_10.dll') {
        $path = Join-Path $env:CUDA_PATH "bin\x64\$dll"
        if (-not (Test-Path -LiteralPath $path)) { $path = Join-Path $env:CUDA_PATH "bin\$dll" }
        Copy-Item -LiteralPath $path -Destination $gpu -Force
    }
    & "$build\remindnn_tests.exe" --cuda
    if ($LASTEXITCODE) { throw 'Device tests failed.' }
}
if ($Lazarus) {
    $tf = 'x86_64-win64'
    $fpc = Get-ChildItem "$Lazarus\fpc\*\bin\$tf\ppcx64.exe" | Sort-Object FullName -Descending | Select-Object -First 1
    if (-not $fpc) { throw 'Expected a Lazarus installation with the bundled Win64 compiler.' }
    $bin = $fpc.DirectoryName
    $homeFpc = Split-Path (Split-Path $bin -Parent) -Parent
    $demo = Join-Path $root 'examples\remindnn'
    [void][IO.Directory]::CreateDirectory("$build\fpc")
    $flags = @('-n','-B','-Mobjfpc','-Sh','-O2','-Xs',"-FD$bin","-Fu$demo","-FU$build\fpc",
               "-FE$build","-Fu$homeFpc\units\$tf\*")
    $gui = @('-WG','-dLCL','-dLCLwin32',"-Fu$Lazarus\lcl\units\$tf","-Fu$Lazarus\lcl\units\$tf\win32",
             "-Fu$Lazarus\components\lazutils\lib\$tf","-Fu$Lazarus\packager\units\$tf")
    & $fpc.FullName @flags "$demo\RemindNNWorker.lpr"
    if ($LASTEXITCODE) { throw 'Worker build failed.' }
    & $fpc.FullName @gui @flags "$demo\RemindNNPanel.lpr"
    if ($LASTEXITCODE) { throw 'Panel build failed.' }
    Copy-Item "$demo\RemindNN.*.ini" -Destination $build -Force
}
if ($MetaEditor) {
    $sources = 'MQL5\Scripts\RemindNN_Train.mq5','MQL5\Indicators\RemindNN_Price.mq5'
    & "$PSScriptRoot\compile_mql.ps1" -MetaEditor $MetaEditor -Sources $sources
    foreach ($file in $sources) {
        $target = Join-Path $build ([IO.Path]::ChangeExtension($file,'.ex5'))
        [void][IO.Directory]::CreateDirectory((Split-Path $target -Parent))
        Copy-Item -LiteralPath (Join-Path $root ([IO.Path]::ChangeExtension($file,'.ex5'))) -Destination $target -Force
    }
}
Write-Output "RemindNN x64   $build"
