# Reporting a security issue

If a checkpoint, DLL or installer can put someone else's computer or data at risk, please [contact me through REMIND.CZ](https://remind.cz/ask-me-via-youtube/?lang=cs) before posting details in a public issue.

Send the component name, version, operating system, a short description of the impact and a way to reply. Leave out trading credentials, private market data, binaries and sensitive reproduction material. We can agree on a private way to exchange details.

## Checking a download

Use the [GitHub releases](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases) for this repository. Compare the SHA-256 of your download with the digest on the corresponding release. RemindNN 1.0.0 binaries are unsigned. A matching checksum confirms the file contents. It does not verify the publisher's identity.

```powershell
Get-FileHash .\RemindNN-1.0.0-win64.zip -Algorithm SHA256
```

Only allow DLL imports in MT5 for code you trust. The two RemindNN examples train a model and display a forecast. They do not need your trading password or permission to place orders.

Tomáš Bělák · [REMIND.CZ](https://remind.cz/)
