"""Startpunkt: reproduziert die gesamte Auswertung.

    python run_analysis.py              # nutzt die gespeicherten Kurse in data/raw
    python run_analysis.py --download   # laedt die Kurse neu von Yahoo Finance

Alle Ergebnisse landen im Ordner results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import analysis as an
from src import backtest as bt
from src import data
from src import metrics as mt
from src import plots
from src import strategies as st
from src.excel_check import write_6040_check

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = OUT / "figures"


def main(download: bool = False):
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    # ---------------- Schritt 1: Daten ----------------
    mpx, rets = data.get_data(download=download)
    checks = {
        "hauptzeitraum": data.check_returns(mpx, rets, "2012-11-30", "2025-12-31"),
        "mit_60_monats_fenster": data.check_returns(mpx, rets, "2010-11-30", "2025-12-31"),
    }
    (OUT / "datenpruefung.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False))
    mpx.loc["2010-11-30":"2025-12-31"].to_csv(OUT / "monatsendkurse.csv", float_format="%.6f")
    rets.loc["2010-12-31":"2025-12-31"].to_csv(OUT / "monatsrenditen.csv", float_format="%.6f")

    # ---------------- Schritt 2 bis 4: Backtest ----------------
    results = bt.run_all(rets, st.STRATEGIES)
    pd.DataFrame({n: r.monthly["wealth"] for n, r in results.items()}).to_csv(
        OUT / "vermoegen_monatlich.csv", float_format="%.2f")
    pd.DataFrame({n: r.monthly["net_return"] for n, r in results.items()}).to_csv(
        OUT / "nettorenditen_monatlich.csv", float_format="%.6f")
    for n, r in results.items():
        slug = n.lower().replace("/", "-").replace(" ", "_")
        r.rebalances.to_csv(OUT / f"umschichtungen_{slug}.csv", float_format="%.6f")
        r.monthly.to_csv(OUT / f"monatsdetails_{slug}.csv", float_format="%.6f")
    write_6040_check(mpx, results["60/40"], OUT / "excel_nachrechnung_60-40.xlsx")

    # ---------------- Schritt 5: Kennzahlen ----------------
    table = mt.comparison_table(results)
    table.to_csv(OUT / "kennzahlen.csv", float_format="%.6f")

    tests = [an.sharpe_difference_test(results["Maximum Sharpe"], results[b])
             for b in ["60/40", "Gleichgewichtung", "Minimum Variance", "Risk Parity"]]
    tests.append(an.sharpe_difference_test(results["Risk Parity"], results["Gleichgewichtung"]))
    pd.DataFrame(tests).to_csv(OUT / "sharpe_signifikanz.csv", index=False, float_format="%.4f")

    # Kontrolle: Was bringt die Optimierung bei gleichem Anleihenanteil?
    ctrl = bt.run_backtest(rets, st.bonds60_rest_equal, name=st.CONTROL_NAME)
    ctrl_tab = pd.DataFrame([mt.summarize(results["60/40"]), mt.summarize(ctrl),
                             mt.summarize(results["Minimum Variance"])]).set_index("Strategie")
    ctrl_tab.to_csv(OUT / "kontrolle_minimum_variance.csv", float_format="%.6f")
    pd.DataFrame([an.sharpe_difference_test(results["Minimum Variance"], ctrl)]).to_csv(
        OUT / "kontrolle_sharpe_test.csv", index=False, float_format="%.4f")

    # ---------------- Abschnitt 3a: Schaetzfehler ----------------
    first = results["Maximum Sharpe"].estimates[bt.FIRST_DECISION]
    an.standard_errors(first).to_csv(OUT / "standardfehler_erste_entscheidung.csv", float_format="%.4f")
    evr = {n: an.estimated_vs_realized(results[n], rets) for n in st.OPTIMIZED}
    pd.concat(evr, axis=1).to_csv(OUT / "geschaetzt_vs_realisiert.csv", float_format="%.6f")
    forecast = an.asset_forecast_power(results, rets)
    (OUT / "prognosekraft_mittelwerte.json").write_text(json.dumps(forecast, indent=2))
    an.mu_per_decision(results["Maximum Sharpe"]).to_csv(
        OUT / "max_sharpe_mittelwerte_und_gewichte.csv", float_format="%.4f")

    # ---------------- Abschnitt 5: Robustheit ----------------
    grid = an.robustness_grid(rets)
    grid.to_csv(OUT / "robustheit_fenster_kosten.csv", index=False, float_format="%.4f")
    an.ledoit_wolf_comparison(rets).to_csv(OUT / "robustheit_ledoit_wolf.csv", index=False,
                                           float_format="%.4f")
    an.subperiods(results).to_csv(OUT / "teilperioden.csv", index=False, float_format="%.4f")
    contrib = {}
    for n, r in results.items():
        c = an.return_contributions(r, rets)
        for period, sl in [("2016-2025", slice("2016", "2025")), ("2016-2020", slice("2016", "2020")),
                           ("2021-2025", slice("2021", "2025"))]:
            contrib[(n, period)] = c.loc[sl].mean() * 12
    pd.DataFrame(contrib).T.rename_axis(["Strategie", "Zeitraum"]).to_csv(
        OUT / "renditebeitraege_pa.csv", float_format="%.5f")

    # ---------------- Schritt 6: Grafiken ----------------
    plots.plot_wealth(results, FIG / "1_vermoegen.png")
    plots.plot_drawdowns(results, FIG / "2_drawdown.png")
    plots.plot_weights(results, st.OPTIMIZED, FIG / "3_gewichte.png")
    frontier = st.efficient_frontier(first)
    points = {}
    for n in st.STRATEGIES:
        w = results[n].rebalances.loc[bt.FIRST_DECISION, [f"target_{a}" for a in data.ASSETS]].to_numpy(float)
        points[n] = (st.port_vol(w, first.cov) * np.sqrt(12), st.port_return(w, first.mu) * 12)
    plots.plot_frontier(frontier, points, FIG / "4_efficient_frontier.png")
    plots.plot_est_vs_real(evr["Maximum Sharpe"],
                           "Maximum Sharpe: geschätzte gegen realisierte Quartalsrendite",
                           plots.STRAT_COLORS["Maximum Sharpe"], FIG / "5_geschaetzt_vs_realisiert.png")

    # ---------------- Kurzer Ueberblick in der Konsole ----------------
    pd.set_option("display.width", 160)
    show = table.copy()
    for c in ["CAGR", "Volatilitaet p.a.", "Max Drawdown"]:
        show[c] = (show[c] * 100).round(2).astype(str) + " %"
    show["Sharpe Ratio"] = show["Sharpe Ratio"].round(2)
    for c in ["Endvermoegen USD", "Handelsvolumen USD", "Kosten USD"]:
        show[c] = show[c].round(0).astype(int)
    print(show.drop(columns="Testmonate").to_string())
    print("\nPrognosekraft historischer Mittelwerte:", forecast)
    print(f"\nErgebnisse gespeichert in {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true", help="Kurse neu von Yahoo laden")
    main(p.parse_args().download)
