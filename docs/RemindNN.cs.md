# RemindNN 1.0 pro Windows x64

[Tomáš Bělák · REMIND.CZ](https://remind.cz) · [English](RemindNN.en.md) · [České zdrojáky s poznámkami přímo u oprav](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/tree/remindnn-cs)

Na grafu chci vědět, ze které svíčky odhad vznikl a která síť ho spočítala. Když během výpočtu změním model, starší výsledek si pořád nese čas i verzi původní sítě. Nové váhy můžu nejdřív prohlédnout, vyzkoušet a teprve potom nasadit.

**RemindNN.dll** načítá graf sítě, učí ho na CPU nebo přes volitelný modul CUDA a počítá odhady na CPU. Samotné DLL stačí Windows x64. Vše běží lokálně. Python, ONNX Runtime ani uživatelský účet u další služby nejsou potřeba. Ukázky neposílají obchodní pokyny.

## Vyzkoušení bez účtu

Rozbalte [ZIP pro Windows x64](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-win64.zip) a spusťte `Demo-CS.cmd`. Otevře panel se syntetickou řadou. Můžete také přímo spustit `RemindNNPanel.exe` a vybrat [Demo-H1.csv](../examples/remindnn/Demo-H1.csv). [Kontrolní běh](RemindNN-check.md) používá program Worker se stropem osmi průchodů. Panel může pokračovat déle.

Na [stránce vydání](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/tag/remindnn-v1.0.0) najdete otisky SHA-256 obou archivů. Před rozbalením porovnejte výsledek příkazu `Get-FileHash .\RemindNN-1.0.0-win64.zip` s otiskem odpovídajícího ZIPu. Soubory nejsou digitálně podepsané. V balíčku je varianta pro CPU. Síť si natrénujete sami.

## První odhad v MetaTraderu 5

1. V MT5 otevřete **Soubor → Otevřít složku dat**. Do `MQL5\Libraries` patří [RemindNN.dll](../MQL5/Libraries/RemindNN.dll), do `MQL5\Scripts` [RemindNN_Train.ex5](../MQL5/Scripts/RemindNN_Train.ex5) a do `MQL5\Indicators` [RemindNN_Price.ex5](../MQL5/Indicators/RemindNN_Price.ex5). Pro vlastní překlad přidejte příslušné zdrojové soubory a [RemindNN.mqh](../MQL5/Include/RemindNN.mqh) do `MQL5\Include`.
2. Obnovte seznam v Navigátoru. Na graf s načtenou historií spusťte **RemindNN_Train**. U vlastních ověřených souborů povolte import DLL. Výchozí režim žádá 4 000 uzavřených svíček, přijme alespoň 200. `Evolution` zapne čtyři sítě ve třech generacích. `UseCUDA` vyžaduje doplněk popsaný níže.
3. V deníku porovnejte validační MSE s odhadem, že další svíčka zavře na stejné ceně. Skript ukládá i slabší výsledek a vypíše varování. Přepsání existujícího modelu vyžaduje `ReplaceExisting=true`. Například pro EURAUD H1 vznikne `MQL5\Files\RemindNN\EURAUD-PERIOD_H1-r16.v4`.
4. Na stejný symbol a časový rámec přidejte **RemindNN_Price**. Modrý bod označuje odhad zavírací ceny právě rozepsané svíčky. Přepočítá se po uzavření další svíčky. Po výměně souboru indikátor znovu připojte. Historické odhady zpětně nedokresluje.

Ukázka pracuje se 16 hodnotami `1000 × ln(C[t] / C[t−1])` ze 17 zavíracích cen. Cílem je výnos následující svíčky ve stejných jednotkách. Z výstupu `y` spočítám cenu jako `C[t] × exp(y / 1000)`. Skript MT5 oddělí trénink a validaci s mezerou přes celou délku okna. Pro samostatný závěrečný test použijte níže uvedený program Worker.

## Panel v Lazaru a samostatný běh

`RemindNNPanel.exe` načítá v češtině `RemindNN.cs.ini`. Volba `-en` použije `RemindNN.en.ini`, volba `-max` maximalizuje okno. Vedle aplikace ponechte DLL a oba jazykové soubory. V MT5 exportujte historii z karty **Svíčky**, chronologicky od nejstarší, bez rozepsané svíčky. Podporováno je 250 až 500 000 cen, sloupec `<CLOSE>` nebo `close`, desetinná tečka, tabulátor, středník nebo čárka. Použijte datum a čas ve formátu MT5 nebo seřaditelný časový údaj v prvním sloupci.

Zvolte zařízení, jednu síť nebo evoluci a upravte vrstvy. Na grafu sledujte aktuální a dosud nejnižší validační chybu. Každý kandidát má vlastní průběh včetně měření před učením. U paralelních sítí se body zapisují v pořadí dokončených měření. **Uložit nejlepší model** vyžaduje nové jméno souboru. Do MT5 přenášejte jen model ze stejného trhu, časového rámce a se stejnou definicí vstupu. Samotný soubor V4 tyto údaje o trhu neověřuje.

```powershell
.\RemindNNPanel.exe "D:\Data\EURAUD-H1.csv" -max -run
.\RemindNNWorker.exe "D:\Data\EURAUD-H1.csv" "D:\Data\single.v4" cpu fit 0
.\RemindNNWorker.exe "D:\Data\EURAUD-H1.csv" "D:\Data\population.v4" cuda evolve 0
```

Panel i Worker nejdříve rozdělí svíčky v poměru 60 / 20 / 20 a až uvnitř každé části sestaví okna. Panel nechá poslední pětinu stranou. Worker ji po výběru modelu jednou vyhodnotí. Uvede MSE sítě, chybu nulového výnosu a relativní pokles chyby. Záporné číslo znamená horší odhad než poslední cena. Změna MSE není výnos z obchodování. Při paralelním spouštění zvolte pro každý proces vlastní výstupní soubor.

## Zápis sítě a pravidla učení

```text
GRU 12 linear 0 concat -1
Dense 8 tanh 0 concat 0
```

Jeden řádek určuje typ vrstvy, šířku, aktivaci, dropout, způsob spojení a čísla vstupů. `-1` je původní okno, vrstvy čísluji od nuly. `concat` vstupy poskládá za sebe, `sum` vyžaduje stejnou šířku. Všechny větve musí vést do poslední vrstvy. Na výstup se automaticky přidá lineární projekce. `Dense` umí `linear`, `tanh`, `relu` i `sigmoid`. U `RNN`, `GRU`, `LSTM` a `Identity` zadejte `linear`. Vnitřní brány rekurentních buněk mají vlastní aktivace.

- Trénink začíná změřením původních vah. Učení, které vše zhorší, může skončit vítězstvím průchodu nula.
- Rychlost učení se při stagnaci půlí. Každé skutečné minimum se uloží. Počítadlo trpělivosti vynuluje až pokles větší než `max(1e−14, předchozí referenční MSE × 1e−5)`. Panel i Worker dávají každé síti osm průchodů bez dostatečného zlepšení, skript MT5 standardně dvanáct. Nula v posledním argumentu Workeru vypíná pevný strop průchodů.
- Evoluce zachová nejlepšího rodiče, kříží rozměrově i funkčně shodné vrstvy a mění váhy, rychlost učení a případně šířku vrstev. Vazby mezi vrstvami lze upravit v editoru. Při změně šířky se nově inicializují nekompatibilní vrstvy.
- Trénink pracuje s MSE. Zvlášť jsou dostupné funkce `RNN_XSDecode` a `RNN_XSLoss`. Z 69 logitů vznikne tabulka 4 × 6 pro horizonty 1, 5, 15 a 60 minut a hranice 5, 10, 20, 30, 50 a 100 spreadů. Stav 0 až 6 udává počet již dosažených hranic při pevném výchozím spreadu. Větší hranice nesmí mít vyšší pravděpodobnost a s časem se pravděpodobnost dosažení nesmí snižovat. Ztráta kombinuje průměrnou zápornou logaritmickou věrohodnost přechodů s průměrnou kvadratickou chybou 24 pravděpodobností. Vrací i gradient. Ukázka příští zavírací ceny tento cíl nepoužívá.

## CUDA 13

[Volitelný modul](https://github.com/RemindCZ/MQL5GPULibrary_LSTM/releases/download/remindnn-v1.0.0/RemindNN-1.0.0-CUDA13-sm86.zip) cílí na výpočetní schopnost 8.6. Ověřil jsem ho na GeForce RTX 3060. Potřebujete kompatibilní ovladač NVIDIA, CUDA Toolkit 13 a běhové knihovny Visual C++ x64. Rozbalte ho zvlášť. Z rozbalené složky doplňku spusťte `.\RemindNN-CUDA\Prepare-CUDA.ps1` nebo ručně zkopírujte čtyři knihovny uvedené v `CUDA.txt`. Skript je načte z místní instalace a odmítne přepsat odlišné soubory.

Připravenou složku `RemindNN-CUDA` přeneste vedle `RemindNN.dll` k panelu nebo do `MQL5\Libraries`. V panelu zvolte **CUDA** nebo ve skriptu nastavte `UseCUDA=true`. Pokud kontrola zařízení selže, ověřte cesty a do té doby zvolte CPU. Predikce se dál počítají na CPU.

## Když odhad chybí

| Co vidím | Co ověřit |
| --- | --- |
| Indikátor nenašel model | Spusťte trénink na stejném symbolu a časovém rámci. V deníku ověřte celý název souboru včetně případné přípony symbolu. |
| Na grafu je jediná modrá tečka | Indikátor začíná okamžikem připojení. Další bod přidá po uzavření další svíčky. |
| Nové váhy nemají vliv | Indikátor načítá soubor při připojení ke grafu. Připojte ho znovu. |
| V deníku je varování o poslední ceně | Síti vyšla na validaci stejná nebo větší chyba než prostému opsání ceny. Původní lepší soubor si ponechte. |

## Sestavení a rozhraní

Otevřete x64 Developer PowerShell pro Visual Studio 2022 s CMake 3.24+ a Ninja v PATH. Druhý příkaz předpokládá CUDA Toolkit 13, ovladač NVIDIA, Lazarus s Win64 FPC a MetaEditor. Cesty upravte podle počítače. Volitelné přepínače lze použít jednotlivě.

```powershell
.\tools\build_remindnn.ps1
.\tools\build_remindnn.ps1 -Cuda -Lazarus C:\lazarus -MetaEditor "C:\Program Files\MetaTrader 5\MetaEditor64.exe"
```

Výstup je v `build-remindnn-cpu` nebo `build-remindnn-gpu`. Pro CUDA přeneste celou složku `RemindNN-CUDA` vedle `RemindNN.dll` i v MT5. Obsahuje `RemindNN.Device.dll` a knihovny CUDA 13. Podle počítače může být potřeba také Microsoft Visual C++ Redistributable x64. `RNN_ProbeCuda` vyzkouší malou síť. Při chybě CUDA vraťte volbu zařízení na CPU.

[Hlavička C](../include/RemindNN.h) · [Pascal](../examples/remindnn/RemindNN.pas) · [Trénink pro MT5](../MQL5/Scripts/RemindNN_Train.mq5) · [Indikátor](../MQL5/Indicators/RemindNN_Price.mq5) · [Testy](../tests/remindnn_tests.cpp)

`RNN_OpenSession` určí počet kroků, vstupních veličin, výstupů a kapacitu fronty. `RNN_StageGraph` vytvoří síť, `RNN_Stage` načte V3/V4. `RNN_Activate` přijme jen aktuální připravenou revizi. `RNN_Submit` si zkopíruje data. `RNN_TryRead` vrací výsledek s časem a verzí. `RNN_StartFit` a `RNN_StartEvolution` pracují na pozadí s vlastní kopií tréninku a validace, každé volání s novým stavem optimalizátoru. Po úspěchu zavolejte `RNN_StageBest`. Před uvolněním úlohy lze váhy uložit přes `RNN_Export`. K předchozí aktivní síti se vrátíte přes `RNN_Rollback`. Dokončené úlohy uvolňujte přes `RNN_Release` a relaci zavřete přes `RNN_Close`.
