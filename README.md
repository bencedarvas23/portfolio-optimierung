# Portfoliooptimierung mit Python

**Research-Projekt · Bence Darvas · Datenstand Dezember 2025**

> Kann ein Anleger mit einer mathematisch optimierten Aufteilung von sechs ETFs über zehn Jahre ein besseres Verhältnis von Rendite zu Risiko erreichen als mit einer einfachen 60/40-Strategie?

Fünf Strategien verwalten je 100’000 USD von Januar 2016 bis Dezember 2025. Sie investieren in sechs ETFs (US-Aktien, Industrieländer, Schwellenländer, US-Anleihen, Gold, Immobilien) und werden jedes Quartal umgeschichtet. Die Optimierungen sehen bei jeder Entscheidung nur Daten, die zu diesem Zeitpunkt bekannt waren. Alle Zahlen sind nach Handelskosten von 0,10 % je gehandeltem Dollar gerechnet.

**Englischer Research-Report (7 Seiten):** [`report.pdf`](report.pdf)

## Ergebnis in vier Sätzen

1. **Maximum Sharpe erzielte die höchste Sharpe Ratio (1,07 gegenüber 0,78 bei 60/40).** Das widerspricht der vorab formulierten Erwartung.
2. **Der Vorsprung ist nicht belastbar.** Er ist gegenüber 60/40 statistisch nicht signifikant, verschwindet bei einem 24-Monats-Schätzfenster und entsteht fast vollständig in den Jahren 2021 bis 2025.
3. **Er beruht nicht auf guten Prognosen.** Die historischen Durchschnittsrenditen zeigten kaum verlässliche Vorhersagekraft. Der Optimierer gewann mit zwei Trendwetten: dem Ausstieg aus Anleihen 2022 und 60 % Gold ab Herbst 2024.
4. **Das robuste Ergebnis liefert Minimum Variance.** Sie senkte die Schwankung in allen neun Testvarianten um rund ein Drittel gegenüber 60/40. Etwa 87 % davon gehen allerdings auf den Anleihenanteil von 60 % zurück, nicht auf die Optimierung.

![Vermögensentwicklung](results/figures/1_vermoegen.png)

## Ergebnistabelle

Testzeitraum Januar 2016 bis Dezember 2025 (120 Monate), 36 Monate Schätzhistorie, 0,10 % Handelskosten.

| Strategie | Endvermögen | CAGR | Volatilität p.a. | Sharpe Ratio | Max. Drawdown | Kosten gesamt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 60/40-Benchmark | 253’642 USD | 9,75 % | 10,02 % | 0,78 | −20,1 % | 288 USD |
| Gleichgewichtung | 239’597 USD | 9,13 % | 10,82 % | 0,68 | −22,2 % | 317 USD |
| Minimum Variance | 195’040 USD | 6,91 % | 6,76 % | 0,73 | −17,6 % | 515 USD |
| **Maximum Sharpe** | **303’993 USD** | **11,76 %** | 9,05 % | **1,07** | **−17,5 %** | 1’155 USD |
| Risk Parity | 204’827 USD | 7,43 % | 7,92 % | 0,70 | −18,3 % | 400 USD |

Die Sharpe Ratio misst die Rendite über dem risikolosen Zins (BIL) je Einheit Schwankung. CAGR ist die durchschnittliche jährliche Wachstumsrate des Vermögens.

## Antworten auf die vorab festgelegten Fragen

**Hauptfrage: Erzielt Maximum Sharpe nach Kosten eine höhere Sharpe Ratio als beide Vergleichsportfolios?**
Ja, im Basisfall mit 1,07 gegenüber 0,78 (60/40) und 0,68 (Gleichgewichtung). Ein Jobson-Korkie-Test (mit Korrektur nach Memmel) ergibt gegenüber 60/40 einen p-Wert von 0,14, der Unterschied ist also nicht signifikant. Gegenüber der Gleichgewichtung liegt der p-Wert bei 0,02. Der Test setzt unabhängige, normalverteilte Monatsrenditen voraus und ist darum nur eine Näherung.

**Minimum Variance: War die realisierte Volatilität geringer?**
Ja, deutlich und stabil: 6,8 % gegenüber 10,0 % (60/40) und 10,8 % (Gleichgewichtung), in allen neun Varianten fast unverändert. Der Optimierer setzte AGG in allen 40 Quartalen an die 60%-Grenze. Im Jahr 2022 schützte das nur wenig (Drawdown −17,6 % statt −20,1 %), weil Aktien und Anleihen gleichzeitig fielen.

Ein Kontrollportfolio mit ebenfalls 60 % AGG und je 8 % in den anderen fünf ETFs zeigt, woher die Risikosenkung kommt:

| Portfolio | Volatilität p.a. | Sharpe Ratio | Max. Drawdown |
| --- | ---: | ---: | ---: |
| 60/40 | 10,02 % | 0,78 | −20,1 % |
| 60 % AGG, Rest gleichgewichtet | 7,19 % | 0,50 | −18,2 % |
| Minimum Variance | 6,76 % | 0,73 | −17,6 % |

Rund 87 % der Volatilitätssenkung erklärt also schon der Anleihenanteil. Die Optimierung senkt die Schwankung nur um weitere 0,4 Prozentpunkte. Sie verbessert aber die Sharpe Ratio (0,73 statt 0,50, p = 0,07), weil sie die übrigen 40 % in Gold und US-Aktien statt in Schwellenländer und Immobilien steckt.

**Risk Parity: Höhere Sharpe Ratio als Maximum Sharpe und geringerer Drawdown als die Gleichgewichtung?**
Teilweise. Der Drawdown war mit −18,3 % kleiner als bei der Gleichgewichtung (−22,2 %). Die Sharpe Ratio lag mit 0,70 aber klar unter Maximum Sharpe und praktisch gleichauf mit der Gleichgewichtung (p-Wert 0,82).

## Warum Maximum Sharpe gewann und warum das kein Beleg für die Methode ist

Der Projektplan erwartete, dass Maximum Sharpe wegen unzuverlässiger Renditeschätzungen schlecht abschneidet. In dieser Stichprobe kam es anders. Die Daten zeigen aber, dass die Begründung trotzdem stimmt.

**Die Renditeschätzungen waren so unsicher wie erwartet.** Bei der ersten Entscheidung im Dezember 2015 lag die geschätzte Jahresrendite von Gold bei −14,9 %, mit einem 95%-Intervall von −33 % bis +3 %. Tatsächlich brachte Gold von 2016 bis 2025 +14,6 % pro Jahr. Über alle 40 Termine und sechs ETFs korrelierten die 36-Monats-Durchschnitte mit den Renditen der folgenden drei Monate mit −0,09, also gar nicht.

![Geschätzte gegen realisierte Rendite](results/figures/5_geschaetzt_vs_realisiert.png)

**Der Gewinn stammt aus zwei Entscheidungen, die sich als Trendwetten lesen lassen.**

- **Juni 2022:** AGG hatte im Schätzfenster nur 0,04 % pro Jahr gebracht. Der Optimierer warf Anleihen komplett aus dem Portfolio und kaufte 46 % Gold. Das ersparte einen Teil der weiteren Anleiheverluste.
- **September 2024:** Gold zeigte im Fenster 11,2 % pro Jahr, SPY 10,5 %. Der Optimierer setzte 60 % Gold und 40 % SPY. Gold stieg danach bis Ende 2025 um 63 %.

**Der Vorsprung gegenüber 60/40 hängt am Zeitraum und am Schätzfenster.** Die Gleichgewichtung schlägt Maximum Sharpe dagegen in allen neun Varianten.

| Sharpe Ratio | 60/40 | Gleichgewichtung | Minimum Variance | Maximum Sharpe | Risk Parity |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2016–2020 | 1,09 | 0,88 | **1,33** | 1,20 | 1,08 |
| 2021–2025 | 0,52 | 0,49 | 0,37 | **1,05** | 0,45 |
| Gesamt, 24 Monate Fenster | **0,781** | 0,678 | 0,711 | 0,775 | 0,691 |
| Gesamt, 36 Monate Fenster | 0,78 | 0,68 | 0,73 | **1,07** | 0,70 |
| Gesamt, 60 Monate Fenster | 0,78 | 0,68 | 0,82 | **1,13** | 0,68 |

In der ersten Hälfte lag Minimum Variance vorne. Mit 24 Monaten Schätzhistorie fällt Maximum Sharpe auf das Niveau von 60/40 zurück und hat den grössten Drawdown aller Strategien (−22,6 %).

**Interview-Fazit:** Maximum Sharpe hat im Rückblick gewonnen, aber nicht weil die Schätzungen gut waren. Der Optimierer hat sich auf zwei bis drei ETFs konzentriert, und diese Wetten gingen in einem Jahrzehnt mit starkem US-Aktien- und Goldmarkt auf. Ein Ergebnis, das an einem einzigen Zeitraum und einer Fenstereinstellung hängt, würde ich nicht in ein echtes Mandat übernehmen.

## Weitere Grafiken

| Grafik | Datei |
| --- | --- |
| Drawdown je Strategie | [`2_drawdown.png`](results/figures/2_drawdown.png) |
| Gewichte der drei Optimierungen je Quartal | [`3_gewichte.png`](results/figures/3_gewichte.png) |
| Efficient Frontier zum ersten Termin | [`4_efficient_frontier.png`](results/figures/4_efficient_frontier.png) |

## Robustheit

- **Handelskosten** spielen kaum eine Rolle, weil quartalsweise nur wenig umgeschichtet wird. Mit 36 Monaten Schätzhistorie bleibt die Rangfolge auch bei 0,25 % je Dollar gleich. Nur beim 24-Monats-Fenster, wo Maximum Sharpe und 60/40 fast gleichauf liegen, entscheiden die Kosten über die Reihenfolge. Maximum Sharpe handelte viermal so viel wie 60/40, zahlte aber in zehn Jahren nur 1’155 USD.
- **60%-Grenze:** Minimum Variance erreichte sie in allen 40 Quartalen (immer AGG), Maximum Sharpe in 31, Risk Parity in keinem.
- **Ledoit-Wolf-Shrinkage** der Kovarianzmatrix verändert wenig. Bei Risk Parity sinkt das Anleihengewicht von 45 % auf 34 %, weil das verwendete Shrinkage-Ziel die Varianzen aller ETFs einander annähert. Alle Werte stehen in `results/robustheit_ledoit_wolf.csv`.

## Grenzen

- Die sechs ETFs sind rückblickend ausgewählt. Gold und US-Aktien waren die stärksten Anlagen des Jahrzehnts, was die Konzentration von Maximum Sharpe begünstigt.
- Zehn Jahre sind ein einziger historischer Verlauf mit 40 Entscheidungen.
- Gehandelt wird zum Monatsendkurs ohne Geld-Brief-Spanne. Die Kosten sind eine Näherung, Steuern und Währungen (CHF-Sicht) sind nicht berücksichtigt.
- Der Signifikanztest unterstellt unabhängige, normalverteilte Renditen.

## Daten und Methode in Kürze

- **Daten:** Um Ausschüttungen und Splits bereinigte Tageskurse von Yahoo Finance, abgerufen am 16. Dezember 2026, gespeichert in `data/raw/`. Monatsendkurs ist der letzte gemeinsame Handelstag aller sieben Kürzel. 158 Monatsendkurse von November 2012 bis Dezember 2025, ohne Lücken. Drei Monatsrenditen wurden mit unbereinigten Kursen und Ausschüttungen von Hand nachgerechnet.
- **Schätzung:** Durchschnittsrenditen, Kovarianzmatrix und BIL-Zins aus den 36 Monaten, die einen Monat vor dem Handelstermin enden.
- **Optimierung:** `scipy.optimize.minimize` mit SLSQP. Gewichte zwischen 0 % und 60 %, Summe 100 %. Maximum Sharpe mit 21 Startwerten.
- **Backtest:** Quartalsweise Umschichtung von Dezember 2015 bis September 2025 (40 Termine). Zwischen den Terminen driften die Gewichte mit den Kursen.

## Selbst nachrechnen

```bash
pip install -r requirements.txt
python run_analysis.py              # rechnet alles mit den gespeicherten Kursen
python -m pytest -q                 # 17 automatische Kontrollen
python run_analysis.py --download   # optional: Kurse neu von Yahoo laden
python report/build_report.py       # englischen Report neu erzeugen (braucht Google Chrome)
```

Die Datei `results/excel_nachrechnung_60-40.xlsx` rechnet die ersten drei Monate der 60/40-Strategie mit Excel-Formeln nach. Das Ergebnis stimmt auf den Cent mit Python überein.

## Projektstruktur

| Datei oder Ordner | Inhalt |
| --- | --- |
| `src/data.py` | Datenimport, Qualitätskontrollen, Monatsrenditen |
| `src/strategies.py` | Zwei feste Gewichtungen, drei Optimierungen, Efficient Frontier |
| `src/backtest.py` | Umschichtungen, Handelskosten, Gewichtsdrift |
| `src/metrics.py` | Kennzahlen und Strategievergleich |
| `src/analysis.py` | Schätzfehler, Robustheit, Teilperioden, Signifikanztest |
| `src/plots.py` | Grafiken |
| `src/excel_check.py` | Excel-Datei zum Nachrechnen |
| `run_analysis.py` | Startpunkt, reproduziert alle Ergebnisse |
| `tests/` | Automatische Kontrollen der Berechnungen |
| `data/raw/` | Gespeicherte Rohdaten mit Quelle und Abrufdatum |
| `results/` | Kennzahlen, Gewichte und Monatsrenditen als CSV, Grafiken |
| `report/` | Erzeugt den englischen Report: Grafiken, HTML und PDF |
| `report.pdf` | Englischer Research-Report |
