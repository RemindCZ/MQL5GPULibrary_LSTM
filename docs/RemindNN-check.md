# RemindNN 1.0 · One hour ahead / O hodinu dopředu

![64 synthetic one-step forecasts](media/remindnn.svg)

[English guide](RemindNN.en.md) · [Český návod](RemindNN.cs.md) · [Demo-H1.csv](../examples/remindnn/Demo-H1.csv) · [64 plotted rows](media/demo-last64.csv)

## Run the reference check / Kontrolní běh

```powershell
.\RemindNNWorker.exe .\examples\remindnn\Demo-H1.csv demo.v4 cpu fit 8
```

Run from the extracted Windows package. Choose a new file name if `demo.v4` exists. The demo launchers open the interactive panel, which stops on a plateau and can run longer than the eight passes used here.

Příkaz spusťte v rozbalené složce balíčku pro Windows. Jestli už `demo.v4` existuje, zvolte nové jméno. Spouštěče ukázky otevírají panel, ve kterém trénink končí při stagnaci. Může tedy proběhnout víc než osm průchodů.

| Measurement / Měření | Reference run / Kontrolní běh |
| --- | ---: |
| Synthetic hourly closes / Syntetické hodinové ceny | 1 000 |
| Train / validation / test windows | 583 / 183 / 183 |
| Seed / batch size / initial learning rate | 2015 / 64 / 0.002 |
| Best validation pass / Nejlepší průchod na validaci | 8 |
| Validation MSE / Validační chyba | 0.321178352 |
| Test MSE, unchanged close / Poslední známá cena | 0.4081266222 |
| Test MSE, GRU / Testovací chyba sítě | 0.3263136746 |

## What I measured

I split the first 600, next 200 and last 200 prices **before** building windows. A window needs 17 closes for 16 returns and one more close for the target. Each block therefore loses its first 17 potential targets. The worker chooses a checkpoint on validation, activates it and submits the 183 test windows to the CPU runtime. The final block never enters the fit.

For target hour `t` the network estimates `r[t] = 1000 × ln(C[t] / C[t−1])`. MSE is the mean of the squared errors in those units. An unchanged close means a predicted return of zero. I plotted `C[t−1] × exp(prediction[t] / 1000)` at hour `t` alongside the observed close. Each orange dot uses only the prices preceding its own target. This is a sequence of one-hour forecasts. It is not a forecast made 64 hours in advance.

The series contains two cycles by construction. A lower error here checks the data path and training loop. It does not measure a trading strategy or the probability of reaching a spread threshold. Small floating-point differences between builds are expected.

## Co měřím

Nejdřív jsem oddělil 600, 200 a 200 cen. Z každých 17 zavíracích cen počítám 16 výnosů. Až osmnáctá cena určuje výsledek. V každém bloku proto ubude 17 možných cílů. Nejlepší váhy vybírám na prostřední části. Posledních 183 oken projde až vybranou sítí.

Chybu počítám z hodnot `1000 × ln(C[t] / C[t−1])`. Prosté opsání ceny odpovídá nulovému výnosu. Pro graf převádím odhad zpět na cenu a kreslím ho k hodině, pro kterou vznikl. Před každou další tečkou už znám předchozí uzavřenou svíčku. V grafu je tedy 64 samostatných hodinových odhadů. Kdybych chtěl předpovídat všech 64 hodin najednou, měl bych úplně jinou úlohu.

Obě periody jsem do řady vložil záměrně. Nižší chyba tady ověřuje cestu dat a trénink sítě. Nevypovídá o výsledku obchodování ani o pravděpodobnosti dosažení násobku spreadu. V posledních desetinných místech se mohou sestavení lišit.

## Fixture definition / Definice vstupní řady

```text
u = 8128
c = 100
for i = 0 .. 999
    u = (48271 × u) mod 2147483647
    r = 0.52 × sin(2πi / 25) + 0.33 × cos(2πi / 87)
    r = r + 1.65 × (u / 2147483647 − 0.5)
    c = c × exp(r / 1000)
    emit(2000-01-01 00:00 + i hours, round(c, 6))
```

[Window code](../examples/remindnn/MarketRows.pas) · [Worker](../examples/remindnn/RemindNNWorker.lpr) · [Numerical and concurrency tests](../tests/remindnn_tests.cpp)
