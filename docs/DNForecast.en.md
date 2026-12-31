# DNForecast 3.3

[Back to RemindNN](../readme.md) · [Česky](DNForecast.cs.md)

**DNForecast 3.3** runs asynchronous multi-market forecasts from MetaTrader 5, Python and C. The Windows x64 distribution includes a CPU reference, ONNX Runtime, a trained six-horizon AUDUSD H1 TCN and the compiled indicator. Each forecast carries a bar origin. Clients submit a copied window and poll for results while other charts continue running.

[Download the Windows release](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/tag/v3.3.0) · [Czech PDF manual](DNForecast_Manual_cs.pdf) · [C ABI](../include/DNForecast.h) · [Research and architecture](ARCHITEKTURA.cs.md)

**[Download the automatic MT5 installer for Windows x64](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/v3.3.0/DNForecast-3.3.0-MT5-Setup.exe)** and double-click it. Select your broker terminal or browse to the location shown by **File → Open Data Folder** in MT5. Check the displayed path and click **Install** to add the indicator, CPU runtime, trained model, smoke test and manual to that profile. [Detection, updates and silent installation](MT5_SETUP.md)

**Design your network in Studio.** Choose CPU or CUDA, then open the architecture editor. Connect LSTM, GRU, RNN, Dense and Identity layers in sequence, in parallel, or through residual sums. Each experiment saves its graph, backend, learning rate and minibatch size. The Windows release bundles the CUDA 13 training runtime. The default MT5 indicator runs exported ONNX models on CPU.

**Train from your chart.** Open BTCUSD H1 (or another symbol), refresh Scripts, and run **DNForecast_Train** with DLL imports enabled. The script fits a time-delay neural network to closed bars, validates the exported ONNX in the production runtime and attaches the indicator. The Windows package needs no Python installation.

**Build a strategy in the browser.** Attach **DNForecast_Bridge** once to a chart in a connected MT5 terminal. Click **Open studio** in Setup, choose the target, supporting markets and trade rules, then start the experiment. Studio collects closed bars, fits the network and plots held-out forecasts, prediction intervals and equity after costs. Its scheduler can repeat the experiment when the data changes, even with the browser closed. The native server also supports CSV and a separate MT5 data directory. [Training and server instructions (Czech)](Native-Studio.cs.txt)

For the supplied AUDUSD model, refresh Indicators in Navigator and attach `DNForecast_Async` to AUDUSD H1. Allow DLL imports for the indicator when MT5 prompts. Its default centre follows the last closed price. To evaluate the neural model set `InpModelFile` to `DNForecast\AUDUSD-H1-TCN.onnx`. Exact broker symbol names and timeframe are checked on load.

For an independent application, use [the Python client](../python/dnforecast.py) or [C example](../examples/forecast.c). The [offline trainer](../examples/train_forecast.py) supports ridge, GRU and a six-block causal TCN. The [replay ledger](../examples/replay_forecast.py) matures labels chronologically. The [execution test](../examples/backtest_strategy.py) uses later bid/ask quotes, commissions and slippage. The frozen TCN issued 529 six-bar forecasts on the October 2026 broker sample. With the documented costs, the rule opened zero trades. [Execution report](research/ICTrading-2026-10.json)

Build the reference with CMake 3.24+ and a C++17 compiler. Set `DN3_ORT_ROOT` to an extracted ONNX Runtime C/C++ SDK to enable custom graphs. Windows can load the reference without a CUDA driver. [Build and package instructions](BUILDING.md)
