# Build and verification

## RemindNN 1.0

Start in the repository root in an x64 Developer PowerShell for Visual Studio 2022. Install CMake and Ninja. For a CPU build and the native tests, run `.\tools\build_remindnn.ps1`. Add `-Lazarus` for the Win64 panel and worker, and `-MetaEditor` for the two EX5 files.

The following build also exercises the optional GPU path. It uses the CUDA 13 Toolkit at `CUDA_PATH` and targets the RTX 3060 used in the [verification record](VALIDATION.md). Change the tool paths to match your installation. Use a fresh output directory for each package and test.

```powershell
.\tools\build_remindnn.ps1 -Cuda -Architecture 86 -Lazarus C:\lazarus `
    -MetaEditor 'C:\Program Files\MetaTrader 5\MetaEditor64.exe'
.\tools\package_remindnn.ps1 -BuildDirectory .\build-remindnn-gpu `
    -Lazarus C:\lazarus -OutputDirectory .\build-remindnn-gpu\release `
    -CudaModule .\build-remindnn-gpu\RemindNN-CUDA\RemindNN.Device.dll
.\tests\test_remindnn_package.ps1 -ReleaseDirectory .\build-remindnn-gpu\release `
    -WorkDirectory .\build-remindnn-gpu\unpacked -Toolkit $env:CUDA_PATH
```

For a CPU-only package, build with both tool paths but omit `-Cuda -Architecture 86`. Substitute `build-remindnn-cpu` throughout and omit `-CudaModule` and `-Toolkit`. To build for a different GPU, use the appropriate `-Architecture` and keep that device DLL separate from the published `sm86` package.

The packaging script copies only the listed files and writes SHA-256 manifests. The [package test](../tests/test_remindnn_package.ps1) checks the archives, compares the MT5 and desktop DLLs and runs the synthetic series in a clean directory. With `-Toolkit` it also prepares the CUDA dependencies twice and repeats training on the GPU. No MT5 terminal or account is required for this check.

## DNForecast 3

The default build produces the portable reference runtime. For the Windows release extract the official Microsoft ONNX Runtime x64 C/C++ SDK 1.23.2 and pass its directory to CMake. The SDK is optional for the reference. The legacy CUDA adapter looks for the version 2.3 DLL alongside DNForecast when opening a DN3V2 bundle.

```powershell
cmake -S . -B build -A x64 "-DDN3_ORT_ROOT=C:/sdk/onnxruntime-win-x64-1.23.2"
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
.\tools\compile_mql.ps1
.\tools\package_forecast.ps1 -OrtSdk C:/sdk/onnxruntime-win-x64-1.23.2
```

For a fresh reference-only build omit DN3_ORT_ROOT. Set DN_BUILD_CUDA=ON to compile the original GPU library and run its checkpoint and adapter tests. DNForecastTrain and DNForecast-Train build with C++17. The Windows packaging script compiles DNForecast Studio with the system .NET Framework compiler. Customers can train and run the release without Python. To exercise the native build alone, configure with `-DCMAKE_DISABLE_FIND_PACKAGE_Python3=TRUE`. When available, Python runs additional development tests. The optional research trainer in the source tree uses PyTorch. The release includes the trained graph, CPU backend license notices and a file hash manifest.

## Windows CUDA DLL

To build the full Studio distribution, configure with both `DN_BUILD_CUDA=ON` and `DN3_ORT_ROOT`. Compile for the GPU architectures that you intend to distribute. The 3.3.0 Windows binaries target compute capability 8.6 with forward-compatible PTX. Supply `-CudaRuntime $env:CUDA_PATH` to `tools/package_forecast.ps1` to bundle the matching CUDA 13 runtime, cuBLAS, cuBLASLt, cuRAND and license notices. The CPU-only package omits this option. A compatible NVIDIA driver is required for GPU training.

Install Visual Studio 2022 with Desktop development with C++, Windows SDK and CUDA build integration. Use a CUDA toolkit compatible with the compiler and deployment driver. Install CMake 3.24+ and Python 3 for tests.

```powershell
cmake -S . -B build -A x64 -DDN_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

Use the architecture supported by the deployment GPU; `86` is for the tested RTX 3060. Multiple architectures can be passed as a quoted semicolon-separated list. CUDA libraries are linked through CMake imported targets. Debug builds use `--config Debug`.

The original solution remains supported:

```powershell
msbuild MQL5GPULibrary_LSTM.sln /m /p:Configuration=Release /p:Platform=x64 /p:DN_CudaVersion=13.0
```

`CudaCodeGeneration` can override the Visual Studio default `compute_86,sm_86`. Debug now builds a DLL as well. C++17 is explicitly enabled for CUDA compilation. Do not mix a prebuilt DLL from another revision with these sources when validating a change.

The MT5 process must find CUDA runtime, cuBLAS and cuRAND runtime libraries from the installed toolkit. CUDA 13 can place runtime DLLs under `bin/x64`. Restart MT5 after changing its environment. Keep libraries from the same compatible toolkit installation.

## Portable tests without a GPU

```sh
cmake -S . -B build-cpu -DDN_BUILD_CUDA=OFF
cmake --build build-cpu --config Release
ctest --test-dir build-cpu -C Release --output-on-failure
```

These compile and execute the same dimension validation and checkpoint parser used by the DLL. Python checks all exported C/CUDA/MQL signatures and shared includes. They do not build or validate the CUDA kernels. GitHub Actions runs this configuration on Windows and Linux.

## GPU regression tests

The default CUDA CMake configuration registers `gpu_api` with CTest. A missing GPU/runtime fails this test rather than silently skipping it. It checks scalar CPU reference recurrences and finite-difference gradient norms, multi-output and stacked networks, exact checkpoint round trips, malformed-state rollback, validation, stop/free and concurrency behavior.

Standalone execution:

```powershell
python tests/test_dll.py build/Release/MQL5GPULibrary_LSTM.dll "$env:CUDA_PATH/bin"
```

Optional memory checking using NVIDIA Compute Sanitizer:

```powershell
& "$env:CUDA_PATH/bin/compute-sanitizer.bat" --tool memcheck --error-exitcode 1 python tests/test_dll.py build/Release/MQL5GPULibrary_LSTM.dll "$env:CUDA_PATH/bin"
```

`Windows GPU checks` is manual and requires an available self-hosted Windows x64 runner with label `cuda`, compiler, toolkit, Python and GPU. It does not automatically execute pull-request code on a private machine.

## MetaEditor verification

Compile the new cross-asset indicator and smoke test against the repository's include files:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/compile_mql.ps1
# Use -MetaEditor 'C:\path\MetaEditor64.exe' for a different installation.
```

The script defaults to IC Trading (MU) MT5 and requires fresh EX5/log output with zero errors and warnings. The execution-policy override applies to this process only. CTest validates DLL/import contracts, not a live chart. After installation, run `LSTM_SmokeTest` with DLL imports enabled, then check the indicator on a demo chart.

## Manual and release package

```powershell
python -m pip install reportlab
python tools/build_manual.py
powershell -NoProfile -ExecutionPolicy Bypass -File tools/package_release.ps1
```

The PDF builder uses Arial/Consolas from Windows Fonts and writes `output/pdf/MQL5GPULibrary_Manual_cs.pdf`. Review rendered pages before distributing a changed document. A reviewed copy is kept under `docs/`. The package requires the Release DLL/import library, compiled EX5 files and PDF, then creates `output/release/MQL5GPULibrary-2.3.0.zip` with a SHA256 manifest. It refuses to overwrite an existing package directory; choose a new `-OutputDirectory` for a new build.

The package installer accepts the terminal **data** directory. `-CopyCudaRuntime -CudaPath <toolkit>` copies `cublas64_13.dll`, `cublasLt64_13.dll` and `curand64_10.dll` from the user's toolkit into MQL5/Libraries. Those third-party binaries are not included in the ZIP. NVIDIA driver and VC++ x64 runtime installation remain separate prerequisites. Close MT5 before upgrading a loaded DLL; use `-Force` only to replace this package's existing files.
