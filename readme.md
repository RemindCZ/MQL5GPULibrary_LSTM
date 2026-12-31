![RemindNN by REMIND.CZ. A GRU forecasts the next close of a synthetic hourly series.](docs/media/remindnn.svg)

[**Download for Windows x64**](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) · [Install in MT5](docs/RemindNN.en.md) · [Česky](docs/README.cs.md) · [Release notes and checksums](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/tag/remindnn-v1.0.0)

# RemindNN for MetaTrader 5

My first forecast is always the same. I copy the last closing price. It costs one assignment in MQL5, and a neural network has to earn the extra work.

RemindNN trains on closed bars and reports the error of **both forecasts**. The indicator plots one blue dot for the next close. If I change the weights while a calculation is in flight, the result still carries the original bar time and model revision.

**[Tomáš Bělák](https://remind.cz/) · REMIND.CZ** &nbsp; / &nbsp; [MIT](LICENSE.txt) &nbsp; / &nbsp; [Build checks](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/actions/workflows/ci.yml)

## Try it on your computer

The [Windows package](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) includes the desktop panel, a command-line worker, the DLL and the compiled MT5 examples. Extract it to a writable folder. The CPU version runs locally without Python, a GPU or a broker login.

| I want to… | First step |
| --- | --- |
| See a network learn | Open `RemindNNPanel.exe` and select [Demo-H1.csv](examples/remindnn/Demo-H1.csv) under `examples/remindnn`. Choose **Start training**. Launch with `-en` for English. |
| Use my MT5 chart | Copy the contents of the package's `MQL5` folder into the terminal's `MQL5` folder. Run **RemindNN_Train**, then attach **RemindNN_Price** to the same chart. [Walkthrough](docs/RemindNN.en.md#first-forecast-in-metatrader-5) |
| Train with CUDA | Add the [CUDA 13 module](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-CUDA13-sm86.zip) and its local dependencies. [Requirements](docs/RemindNN.en.md#cuda-13) |
| Embed the runtime | Start with the [C header](include/RemindNN.h), [MQL5 imports](MQL5/Include/RemindNN.mqh) or [Free Pascal unit](examples/remindnn/RemindNN.pas). |

The two RemindNN examples send no orders. The script saves a model even when it loses to the last close. Check the validation log before using the file.

## Read the chart above

The cyan line is the synthetic close. Each orange dot is the estimate made from the preceding 17 closes, aligned with its target hour. The chart shows the **last 64 of 183 held-out forecasts**, including the turns the network missed.

Run this from the extracted folder in PowerShell with a new output filename.

```powershell
.\RemindNNWorker.exe .\examples\remindnn\Demo-H1.csv demo.v4 cpu fit 8
```

On this deliberately patterned series the network's mean squared error was **0.326314**. Copying the previous close gave **0.408127**. These numbers check the implementation on the supplied data. They say nothing about profitability on a market. [Reproduce the measurement](docs/RemindNN-check.md) · [Plotted values](docs/media/demo-last64.csv)

## From a graph to a forecast

```text
GRU 12 linear 0 concat -1
Dense 8 tanh 0 concat 0
```

The panel starts with these two layers. The GRU reads 16 consecutive returns. A dense layer transforms the final representation before a linear output estimates the next return. You can also branch LSTM, Elman RNN and GRU layers, join them by concatenation or add equal-width branches.

- **Training** scores the starting weights first, reduces the learning rate on a plateau and keeps the best validation checkpoint. The worker reserves a separate final test.
- **Evolution** trains candidates in parallel, exchanges compatible layers and can mutate layer widths. The panel runs four candidates across three generations.
- **Inference** stays on CPU. The DLL keeps the current model available during fitting. An explicit activation changes it. One previous version remains available for rollback.

[Build from source](docs/BUILDING.md) · [Runtime tests](tests/remindnn_tests.cpp) · [Forecast lifecycle](docs/RemindNN.en.md#calling-the-library) · [Validation history](docs/VALIDATION.md)

## Other tools in this repository

| Tool | Use it for | Resources |
| --- | --- | --- |
| **DNForecast 3.3** | Multi-market history, Studio, ONNX and scheduled experiments | [Overview](docs/DNForecast.en.md) · [Windows installer](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/v3.3.0/DNForecast-3.3.0-MT5-Setup.exe) · [C API](include/DNForecast.h) |
| **MQL5GPULibrary_LSTM 2.3** | Direct CUDA graph construction and the original `DN_*` API | [Examples](docs/CUDA.en.md) · [API](docs/API.md) · [Czech manual](docs/MANUAL.cs.md) |

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Report a problem](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/issues/new/choose) · [Security](SECURITY.md) · [REMIND.CZ](https://remind.cz/)
