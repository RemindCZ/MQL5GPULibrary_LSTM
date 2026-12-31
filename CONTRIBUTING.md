# Contributing to REMIND.CZ

A small case that fails twice on the same input helps me more than a screenshot of a good run. I read reports in English and Czech.

[Report a problem](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/issues/new/choose) · [Build instructions](docs/BUILDING.md) · [Report a security issue privately](SECURITY.md)

## Give me a run I can reproduce

1. Name the component, release, operating system and backend. For CUDA include the GPU, driver and Toolkit version. For MT5 include the terminal build and whether the bar had closed.
2. Start with [Demo-H1.csv](examples/remindnn/Demo-H1.csv) or a short synthetic series. Include the graph, seed, window length, command, expected result and observed result.
3. For a change to the maths, keep the same chronological split and baseline. Report validation and final test errors separately. An independent reference calculation or a finite difference is particularly useful.

Please keep account details, broker logs, credentials, private prices and trained checkpoints out of issues and commits. Distribute compiled files as release assets.

## Before opening a pull request

- Run the portable CMake and CTest checks. For CUDA changes, also build the device DLL and run the GPU tests. Compile affected MQL5 sources in MetaEditor. State which checks you ran and which you could not run.
- Keep the C header and MQL5 imports in sync. For RemindNN check the [Pascal unit](examples/remindnn/RemindNN.pas) too. Document changes in the relevant guide and [changelog](CHANGELOG.md).
- Check shape arithmetic before allocations and kernel launches. A failed checkpoint load must leave the active model intact. Avoid holding the registry mutex during GPU work, model locking or thread joins. Use the model's CUDA stream.
- Cover the original failure with a regression test. Keep unrelated formatting changes separate.

The portable workflow runs on Windows and Linux. The manual GPU workflow uses a configured Windows runner with the `cuda` label. Keep untrusted pull requests off that runner.
