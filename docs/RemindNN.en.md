# RemindNN 1.0 for Windows x64

[Tomáš Bělák · REMIND.CZ](https://remind.cz) · [Česky](RemindNN.cs.md) · [C interface](../include/RemindNN.h) · [Free Pascal](../examples/remindnn/RemindNN.pas)

RemindNN trains a candidate in the background while forecasts continue on the current weights. Every forecast returns its input time and model revision. The caller decides when to switch models and can roll back one revision. CPU training and inference require only the Windows x64 DLL. CUDA accelerates training and validation through a separate module. The examples run locally without Python or ONNX Runtime and send no orders.

## Start without an account

Extract the [Windows x64 ZIP](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) and open `Demo-EN.cmd`. It starts the panel on the included synthetic series. For manual launch, run `RemindNNPanel.exe -en` and open [Demo-H1.csv](../examples/remindnn/Demo-H1.csv). The [reference check](RemindNN-check.md) uses the command-line worker with a fixed eight-pass ceiling. A panel run can continue beyond that point.

The [release page](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/tag/remindnn-v1.0.0) lists the SHA-256 digest for each ZIP. Compare it with `Get-FileHash .\RemindNN-1.0.0-win64.zip` before extracting. The files are unsigned. The ZIP contains the default CPU runtime and no trained model.

## First forecast in MetaTrader 5

1. Select **File → Open Data Folder** and open `MQL5`. Put [RemindNN.dll](../MQL5/Libraries/RemindNN.dll) in `Libraries`, [RemindNN_Train.ex5](../MQL5/Scripts/RemindNN_Train.ex5) in `Scripts` and [RemindNN_Price.ex5](../MQL5/Indicators/RemindNN_Price.ex5) in `Indicators`. To compile the [script](../MQL5/Scripts/RemindNN_Train.mq5) and [indicator](../MQL5/Indicators/RemindNN_Price.mq5), also place [RemindNN.mqh](../MQL5/Include/RemindNN.mqh) in `Include`.
2. Refresh Navigator. Run **RemindNN_Train** on a chart with history and allow DLL imports for the verified binaries. The script requests 4,000 closed bars and requires at least 200. Enable `Evolution` to train four candidates across three generations. `UseCUDA` requires the companion module below.
3. Compare validation MSE with the unchanged close in the log. A warning accompanies any saved model that fails to beat this reference. Set `ReplaceExisting=true` to replace a file. The EURAUD H1 example uses `MQL5\Files\RemindNN\EURAUD-PERIOD_H1-r16.v4`.
4. Attach **RemindNN_Price** to the same chart. Each blue dot forecasts the close of the current bar from the previous 17 closes. It updates once per closed bar. The indicator does not backfill old forecasts. Reload it to switch model files.

Each input step is `1000 × ln(C[t] / C[t−1])`. The target is the next log return at the same scale. The displayed price is `C[t] × exp(y / 1000)`. The script separates training and validation by a full lookback. Use the standalone worker for an independent test period.

## Standalone tools

Keep `RemindNN.dll` and both INI files next to the executable. Start `RemindNNPanel.exe -en -max` for the English panel. The default language is Czech. Export 250–500,000 closed bars in chronological order from the MT5 **Bars** tab. Use MT5 date and time columns or a sortable timestamp in the first column, a `<CLOSE>` or `close` column, a decimal point and tab, semicolon or comma delimiters.

```powershell
.\RemindNNPanel.exe "D:\Data\EURAUD-H1.csv" -en -max -run
.\RemindNNWorker.exe "D:\Data\EURAUD-H1.csv" "D:\Data\single.v4" cpu fit 0
.\RemindNNWorker.exe "D:\Data\EURAUD-H1.csv" "D:\Data\population.v4" cuda evolve 0
```

The panel and worker split raw bars into chronological 60/20/20 blocks before creating windows. The panel plots each completed validation measurement, including the initial weights, alongside the best result so far. Parallel measurements appear in completion order. The worker scores the selected model once on the final 20% and reports MSE relative to the zero-return forecast. A reduction in error does not establish trading profitability. Use a new output file for each run. A V4 file stores weights and topology. Verify the input definition, symbol and timeframe yourself when moving models between programs.

## Architecture and training

```text
GRU 12 linear 0 concat -1
Dense 8 tanh 0 concat 0
```

Each line gives the type, width, activation, dropout, merge and parent indices. `-1` refers to the input. Nodes are numbered from zero. `sum` requires equal widths, `concat` joins the inputs. All branches must reach the last node. A linear readout is added automatically. `Dense` accepts `linear`, `tanh`, `relu` and `sigmoid`. Use `linear` in the activation field of `RNN`, `GRU`, `LSTM` and `Identity`. Recurrent cells retain their internal activations.

- The original weights compete at epoch zero. A plateau halves the learning rate at intervals. Every lower validation MSE is saved. Only improvements exceeding `max(1e−14, reference MSE × 1e−5)` reset patience. The panel and worker use eight passes of patience per candidate. The MT5 default is twelve. A worker epoch ceiling of zero allows training until the plateau.
- Evolution retains the best parent, crosses matching layers and perturbs parameters, learning rates and optionally layer widths. Incompatible layers are initialized again after a resize. The graph editor controls the connections.
- Standard fitting optimizes MSE. `RNN_XSDecode` and `RNN_XSLoss` are separate mathematical utilities. They map 69 logits to four horizons (1, 5, 15, 60 minutes) and six thresholds (5, 10, 20, 30, 50, 100 initial spreads). The observed state at each horizon counts thresholds already reached, from 0 to 6. The maximum excursion cannot decrease. The loss combines mean transition negative log likelihood with mean squared error over the 24 probabilities and returns the logit gradient. The next-close examples do not train this objective.

## CUDA 13

The [optional module](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-CUDA13-sm86.zip) targets compute capability 8.6. I tested it on a GeForce RTX 3060. It needs a compatible NVIDIA driver, CUDA Toolkit 13 and the x64 Visual C++ runtime. Extract it separately. From the extracted add-on directory run `.\RemindNN-CUDA\Prepare-CUDA.ps1` or copy the four libraries listed in `CUDA.txt` manually. The script reads only the installed toolkit and will refuse conflicting files.

Place the prepared `RemindNN-CUDA` folder alongside `RemindNN.dll` in the desktop folder or in `MQL5\Libraries`. Choose **CUDA** in the panel or set `UseCUDA=true` in the training script. If the device check fails, verify the paths and use CPU until it succeeds. Inference stays on CPU.

## If a forecast is missing

| What you see | Check first |
| --- | --- |
| No model file | Run the training script on the same symbol and timeframe. Check the log for the exact path, including any symbol suffix. |
| A single blue point | The example starts when attached. Each subsequent closed bar adds a forecast. |
| New weights have no effect | The indicator freezes its model on attach. Reload it to switch files. |
| A warning about the unchanged close | The candidate missed the validation benchmark. Keep the prior file if it performed better. |

## Build and test

Use the Visual Studio 2022 x64 Developer PowerShell with CMake 3.24+ and Ninja on PATH. The optional switches can be used independently. The second command assumes a CUDA 13 toolkit and compatible driver, Lazarus with bundled Win64 FPC and MetaEditor. Adjust the paths as needed.

```powershell
.\tools\build_remindnn.ps1
.\tools\build_remindnn.ps1 -Cuda -Lazarus C:\lazarus -MetaEditor "C:\Program Files\MetaTrader 5\MetaEditor64.exe"
```

The build script runs [native regression tests](../tests/remindnn_tests.cpp) and writes to `build-remindnn-cpu` or `build-remindnn-gpu`. For CUDA, keep the entire `RemindNN-CUDA` directory next to `RemindNN.dll`. It includes `RemindNN.Device.dll` and matching CUDA 13 dependencies. The module may also require the x64 Visual C++ Redistributable. `RNN_ProbeCuda` runs a small graph before a device job. Choose CPU explicitly if the device is unavailable.

## Calling the library

Open a session with `RNN_OpenSession`. Stage text with `RNN_StageGraph` or a V3/V4 checkpoint with `RNN_Stage`, then pass the returned revision to `RNN_Activate`. `RNN_Submit` copies a row of data ordered by time, then feature. Poll `RNN_TryRead` and verify origin and version. `RNN_StartFit` and `RNN_StartEvolution` copy training and validation rows and start with fresh optimizer state. Supply disjoint time blocks and keep test rows outside this call. Use `RNN_StageBest` after success, then `RNN_Export` to save or `RNN_Activate` to promote. `RNN_Rollback` restores the previous active model. Release completed jobs with `RNN_Release`. `RNN_Close` cancels pending work without blocking the client.
