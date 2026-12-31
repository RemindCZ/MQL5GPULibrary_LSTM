![RemindNN od REMIND.CZ. Síť GRU a odhady další zavírací ceny na syntetické hodinové řadě.](media/remindnn.svg)

[**Stáhnout pro Windows x64**](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) · [Návod pro MT5](RemindNN.cs.md) · [České zdrojáky s poznámkami](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/tree/remindnn-cs) · [English](../readme.md)

# RemindNN pro MetaTrader 5

Na první předpověď mi stačí jediný řádek v MQL5. Opíšu poslední zavírací cenu. Teprve když tuhle primitivní předpověď síť na dalších datech překoná, začíná mě zajímat, co se vlastně naučila.

Proto v deníku najdete **obě chyby vedle sebe**. Na grafu uvidíte modrý bod tam, kde síť očekává zavírací cenu právě rozepsané svíčky. Každý výsledek si nese čas poslední uzavřené svíčky a číslo verze sítě.

**[Tomáš Bělák](https://remind.cz/) · REMIND.CZ** &nbsp; / &nbsp; [Licence MIT](../LICENSE.txt) &nbsp; / &nbsp; [Výsledky sestavení](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/actions/workflows/ci.yml)

## Kde začít

[Balíček pro Windows](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) rozbalte do složky, kam můžete zapisovat. Najdete v něm panel v Lazaru, program pro dávkové zpracování, knihovnu a přeložené soubory pro MT5. Ukázku spustíte bez Pythonu, grafické karty NVIDIA i připojení k brokerovi.

| Co mě zajímá | První krok |
| --- | --- |
| Chci vidět, jak se síť učí | Spusťte `RemindNNPanel.exe`. Přes **Otevřít historii MT5** vyberte `examples\remindnn\Demo-H1.csv` a stiskněte **Spustit trénink**. |
| Chci odhad ve vlastním grafu | Do datové složky MT5 přeneste obsah složky `MQL5`. Na stejném grafu spusťte **RemindNN_Train** a potom přidejte **RemindNN_Price**. [Podrobný postup](RemindNN.cs.md#první-odhad-v-metatraderu-5) |
| Chci trénovat na grafické kartě | Přidejte [modul pro CUDA 13](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-CUDA13-sm86.zip) a knihovny z místní instalace CUDA. [Požadavky](RemindNN.cs.md#cuda-13) |
| Píšu vlastní aplikaci | Použijte rozhraní pro [C a C++](../include/RemindNN.h), [MQL5](../MQL5/Include/RemindNN.mqh) nebo [Free Pascal](../examples/remindnn/RemindNN.pas). |

Skript uloží i síť, která poslední cenu na validaci nepřekonala. Upozornění vypíše do deníku. Skript ani indikátor RemindNN neodesílají obchodní pokyny.

## Co přesně je na obrázku

Tyrkysová čára spojuje zavírací ceny ze [syntetické řady](../examples/remindnn/Demo-H1.csv). Každá oranžová tečka je odhad ze 17 předchozích cen. Zobrazil jsem posledních 64 ze 183 testovacích oken. Všimněte si hlavně míst, kde se řada otočila a síť ještě chvíli pokračovala původním směrem.

V rozbalené složce spusťte z PowerShellu následující příkaz. Pro další běh zvolte nové jméno výstupního souboru.

```powershell
.\RemindNNWorker.exe .\examples\remindnn\Demo-H1.csv demo.v4 cpu fit 8
```

Síti vyšla na odložených datech střední kvadratická chyba **0,326314**, prostému opsání poslední ceny **0,408127**. V řadě jsou záměrně pravidelné složky. Výsledek slouží ke kontrole výpočtu. O ziskovosti na skutečném trhu nic nevypovídá. [Jak výpočet zopakovat](RemindNN-check.md) · [Hodnoty v grafu](media/demo-last64.csv)

## Co lze na síti změnit

```text
GRU 12 linear 0 concat -1
Dense 8 tanh 0 concat 0
```

Takto vypadá výchozí zapojení v panelu. Dvanáct buněk GRU zpracuje 16 po sobě jdoucích výnosů. Za nimi je osm neuronů s aktivací tanh a lineární výstup. V editoru lze přidat LSTM, Elmanovu síť i další větve. Výstupy můžete spojit vedle sebe nebo při stejné šířce sečíst.

- **Trénink** změří i původní váhy. Při stagnaci snižuje rychlost učení a uchová nejlepší výsledek z validace. Worker jej pak prověří na poslední pětině dat.
- **Evoluce** učí více sítí souběžně. Kříží kompatibilní vrstvy, mění váhy, rychlost učení a volitelně i počty neuronů. V panelu běží čtyři sítě ve třech generacích.
- **Predikce** používá CPU. Během tréninku může graf dál pracovat s původní sítí. V rozhraní DLL lze novou verzi aktivovat a vrátit se k té předchozí.

## Další nástroje v repozitáři

| Nástroj | K čemu se hodí | Odkazy |
| --- | --- | --- |
| **DNForecast 3.3** | Více trhů, Studio, ONNX a plánované tréninky | [Instalátor pro Windows](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/v3.3.0/DNForecast-3.3.0-MT5-Setup.exe) · [Český manuál](DNForecast.cs.md) · [Studio](Native-Studio.cs.txt) |
| **MQL5GPULibrary_LSTM 2.3** | Přímé sestavení grafu v CUDA přes původní funkce `DN_*` | [Příručka](MANUAL.cs.md) · [PDF](MQL5GPULibrary_Manual_cs.pdf) · [API](API.md) |

[Sestavení a příklady](RemindNN.cs.md) · [Přehled změn](../CHANGELOG.md) · [Nahlásit chybu](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/issues/new/choose) · [REMIND.CZ](https://remind.cz/)
