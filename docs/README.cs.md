# MQL5GPULibrary_LSTM — český návod

## RemindNN 1.0 pro Windows x64

Zatímco se další síť učí, graf dál používá původní model. Každý odhad má čas svíčky i číslo verze. Po validaci můžete nejlepší síť uložit, nasadit a případně se vrátit k předchozí. Pro CPU stačí jediná DLL. Pro trénink na GPU je k dispozici modul CUDA. Model můžete připravit také v samostatném panelu v Lazaru.

[Návod, zdrojové kódy a příklady](RemindNN.cs.md) · [RemindNN.dll](../MQL5/Libraries/RemindNN.dll) · [Trénink v MT5](../MQL5/Scripts/RemindNN_Train.ex5) · [Indikátor](../MQL5/Indicators/RemindNN_Price.ex5)

## DNForecast

**[Stáhnout automatický instalátor pro MT5 a Windows x64](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/v3.3.0/DNForecast-3.3.0-MT5-Setup.exe)**. Spusťte EXE dvojklikem. Vyberte svůj terminál ze seznamu nebo zvolte jeho datovou složku ručně a klikněte na **Nainstalovat**. Instalátor do tohoto profilu přidá celý predikční balíček a ověří kontrolní součty souborů. Po dokončení obnovte v Navigátoru seznam indikátorů. Na graf AUDUSD H1 přidejte `DNForecast_Async` a v nastavení indikátoru povolte import DLL. [Podrobnosti instalace](MT5_SETUP.md)

**DNForecast 3.0** zpracovává prognózy na pozadí ze stejného vstupu v MT5, Pythonu i C. Balíček obsahuje indikátor, referenci poslední ceny, ONNX Runtime pro CPU a volitelnou TCN pro AUDUSD H1. Historické testy porovnávají jednotlivé horizonty a do simulace obchodování zahrnují skutečné kotace bid/ask. [Instalace a manuál DLL](DNForecast.cs.md) · [PDF](DNForecast_Manual_cs.pdf) · [Výsledek na říjnových datech](research/ICTrading-2026-10.json)

**Vlastní model pro BTCUSD.** Jednou přidejte na graf experta **DNForecast_Bridge** a otevřete **DNForecast Studio** z instalátoru. V prohlížeči zadejte BTCUSD, H1 a pomocné symboly brokera. Studio získá data, natrénuje síť a zobrazí chybu, intervaly, obchody i kapitál po nákladech. Pro opakování zvolte Automatizaci. Windows klient i server pracují bez Pythonu. [Postup pro MT5 i samostatný server](Native-Studio.cs.txt)

## Knihovna CUDA 2.3

Autor: **Tomáš Bělák**. Verze **2.3.0** podporuje acyklické grafy LSTM, GRU, RNN, Dense a Identity s libovolnou hloubkou, šířkami, větvením, konkatenací a reziduálními součty v mezích paměti a validovaných rozměrů. Obsahuje AdamW, dropout, ořezávání gradientů, asynchronní trénink a checkpointy V4.

**[Komplexní PDF manuál](MQL5GPULibrary_Manual_cs.pdf)** · [Text manuálu](MANUAL.cs.md) · [Ověřené testy](VALIDATION.md)

Nový indikátor `LSTM_CrossAsset_Forecast` předpovídá několik budoucích uzavíracích cen cílového grafu s pomocí dalších trhů. Výchozí nastavení je AUDUSD H1 a NZDUSD, USDJPY, USDCAD; použijte přesné názvy z IC Trading Market Watch. Komodity lze zvolit také. Vstupem jsou uzavřené svíčky, normalizace používá jen trénovací období a kandidát musí standardně překonat persistenci na oddělené chronologické validaci. Bez vyhovujícího modelu se zobrazuje šedá reference. Žádná z uvedených měn nemá tímto doloženou predikovatelnost.

Samostatné použití bez MT5 zajišťuje `python/mql5gpu.py` a příklady `examples/train_csv.py`, `examples/predict_csv.py`. Uložený model zahrnuje váhy i metadata normalizace; Windows x64, NVIDIA GPU a příslušný CUDA runtime jsou stále potřebné.

## Sestavení

Potřebujete 64bitová Windows, Visual Studio 2022 s C++ nástroji, kompatibilní NVIDIA CUDA Toolkit a ovladač, NVIDIA GPU, CMake 3.24+ a Python 3 pro testy.

```powershell
cmake -S . -B build -A x64 -DDN_BUILD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

Architekturu `86` upravte podle GPU; odpovídá zde ověřené RTX 3060. DLL vznikne v `build/Release`. [Podrobnosti sestavení a testů](BUILDING.md).

## Instalace do MT5

1. DLL zkopírujte do `MQL5/Libraries` v datové složce terminálu.
2. Oba soubory z `MQL5/Include/` zkopírujte do `MQL5/Include`.
3. Indikátory a skript `LSTM_SmokeTest.mq5` umístěte do odpovídajících složek. Soubor `LSTM_Pure_MTF_EA.mq5` patří při použití jako EA do `MQL5/Experts`.
4. Zajistěte dostupnost CUDA runtime, cuBLAS a cuRAND pro proces terminálu, povolte import DLL a zdroje zkompilujte v MetaEditoru.
5. Spusťte smoke test se syntetickými daty. Skript neprovádí obchody.

## Důležité podmínky rozhraní

- `DN_AddLayerEx`: `act=0` LSTM, `1` GRU, `2` RNN. `ln` musí být nula; layer normalization není implementována.
- `layout=0`; vstupní pole má pořadí vzorek → čas → příznak. `in=délka_sekvence*počet_příznaků`.
- Rozměry musí být kladné, dropout v intervalu 0 až méně než 1, hodnoty konečné a reprezentovatelné jako float32.
- Během tréninku jsou dostupné stav, telemetrie, výsledky a požadavek na zastavení. Predikce, změny a serializace stejného modelu vracejí neúspěch bez čekání.
- Pořadí desetinných výstupů `DN_GetProgressAll` začíná **lr, mse, best_mse**.
- `DN_Free` požádá o zastavení a počká na dokončení pracovníka. Poté handle nepoužívejte.
- Neplatný checkpoint zachová původní model. Úspěšné načtení obnoví váhy a architekturu, ale vymaže trénovací data a stav optimalizátoru.

[Úplný kontrakt API](API.md) · [Přehled oprav](../CHANGELOG.md)

Nový indikátor a smoke test byly zkompilovány v IC Trading MetaEditoru bez chyb a varování. Předpřipravený balíček obsahuje DLL i EX5 a instalátor; konkrétní brokerovou historii a běh na živém grafu je nutné ověřit v terminálu. Testy knihovny neověřují výnosnost obchodní strategie.
