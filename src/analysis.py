"""Zusatzauswertungen: Schaetzfehler, Robustheit, Teilperioden, Signifikanz.

Diese Funktionen beantworten die Fragen aus Abschnitt 3a und 5 des README:
Wie gut waren die Renditeschaetzungen? Haengt die Rangfolge vom
Schaetzfenster, von den Kosten oder vom Zeitraum ab?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import backtest as bt
from . import metrics as mt
from . import strategies as st
from .data import ASSETS, RISK_FREE


def standard_errors(est: st.Estimates) -> pd.DataFrame:
    """Mittelwert und Standardfehler der Renditeschaetzung je ETF (annualisiert)."""
    sd = np.sqrt(np.diag(est.cov))
    se = sd / np.sqrt(est.n_obs)
    df = pd.DataFrame({
        "Mittelwert p.a.": est.mu * 12,
        "Standardfehler p.a.": se * 12,
        "Volatilitaet p.a.": sd * np.sqrt(12),
    }, index=ASSETS)
    df["95%-Intervall von"] = df["Mittelwert p.a."] - 1.96 * df["Standardfehler p.a."]
    df["95%-Intervall bis"] = df["Mittelwert p.a."] + 1.96 * df["Standardfehler p.a."]
    df["t-Wert"] = df["Mittelwert p.a."] / df["Standardfehler p.a."]
    return df


def estimated_vs_realized(res: bt.BacktestResult, rets: pd.DataFrame) -> pd.DataFrame:
    """Je Umschichtung: geschaetzte Quartalsrendite gegen die danach realisierte
    (vor Kosten, mit Gewichtsdrift innerhalb des Quartals)."""
    rows = []
    for date, est in res.estimates.items():
        w = res.rebalances.loc[date, [f"target_{a}" for a in ASSETS]].to_numpy(float)
        nxt = rets.loc[date + pd.offsets.MonthEnd(1): date + pd.offsets.MonthEnd(3), ASSETS]
        growth = (1 + nxt).prod().to_numpy()
        rows.append({
            "date": date,
            "geschaetzt_quartal": (1 + w @ est.mu) ** 3 - 1,
            "realisiert_quartal": float(w @ growth - 1),
        })
    return pd.DataFrame(rows).set_index("date")


def asset_forecast_power(results: dict, rets: pd.DataFrame) -> dict:
    """Wie gut sagt die 36-Monats-Durchschnittsrendite die Rendite der naechsten
    drei Monate voraus? Korrelation ueber alle ETFs und Entscheidungen."""
    any_res = next(iter(results.values()))
    est_all, real_all = [], []
    for date, est in any_res.estimates.items():
        nxt = rets.loc[date + pd.offsets.MonthEnd(1): date + pd.offsets.MonthEnd(3), ASSETS]
        est_all.append(est.mu)
        real_all.append(nxt.mean().to_numpy())
    e = np.concatenate(est_all)
    r = np.concatenate(real_all)
    # Rangkorrelation innerhalb jedes Termins: Sagt die Reihenfolge der
    # historischen Mittelwerte die Reihenfolge der naechsten Renditen voraus?
    within = [stats.spearmanr(a, b).statistic for a, b in zip(est_all, real_all)]
    return {
        "korrelation_gesamt": float(np.corrcoef(e, r)[0, 1]),
        "mittlere_rangkorrelation_je_termin": float(np.mean(within)),
        "anteil_termine_mit_positiver_rangkorrelation": float(np.mean(np.array(within) > 0)),
        "anzahl_termine": len(est_all),
    }


def mu_per_decision(res: bt.BacktestResult) -> pd.DataFrame:
    """Historische Mittelrenditen (p.a.) und Gewichte je Entscheidung."""
    rows = []
    for date, est in res.estimates.items():
        row = {"date": date}
        row.update({f"mu_pa_{a}": m * 12 for a, m in zip(ASSETS, est.mu)})
        row.update({f"w_{a}": res.rebalances.loc[date, f"target_{a}"] for a in ASSETS})
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def robustness_grid(rets, windows=(24, 36, 60), costs=(0.0, 0.001, 0.0025)) -> pd.DataFrame:
    rows = []
    for win in windows:
        for c in costs:
            results = bt.run_all(rets, st.STRATEGIES, window=win, cost_rate=c)
            tab = mt.comparison_table(results)
            ranks = tab["Sharpe Ratio"].rank(ascending=False).astype(int)
            for name, r in results.items():
                rows.append({
                    "Fenster (Monate)": win, "Kosten (bp)": int(round(c * 1e4)),
                    "Strategie": name,
                    "Sharpe Ratio": tab.loc[name, "Sharpe Ratio"],
                    "Rang Sharpe": ranks[name],
                    "Volatilitaet p.a.": tab.loc[name, "Volatilitaet p.a."],
                    "Max Drawdown": tab.loc[name, "Max Drawdown"],
                    "CAGR": tab.loc[name, "CAGR"],
                    "Endvermoegen USD": tab.loc[name, "Endvermoegen USD"],
                    "Umschichtungen an 60%-Grenze": int((r.rebalances["n_at_cap"] > 0).sum())
                    if name in st.OPTIMIZED else np.nan,
                })
    return pd.DataFrame(rows)


def ledoit_wolf_comparison(rets, windows=(24, 36, 60)) -> pd.DataFrame:
    rows = []
    for win in windows:
        for name in ["Minimum Variance", "Risk Parity"]:
            for method in ["sample", "ledoit_wolf"]:
                r = bt.run_backtest(rets, st.STRATEGIES[name], name, window=win,
                                    cov_method=method)
                s = mt.summarize(r)
                w = r.rebalances[[f"target_{a}" for a in ASSETS]]
                rows.append({
                    "Fenster (Monate)": win, "Strategie": name,
                    "Kovarianz": "Stichprobe" if method == "sample" else "Ledoit-Wolf",
                    "Sharpe Ratio": s["Sharpe Ratio"],
                    "Volatilitaet p.a.": s["Volatilitaet p.a."],
                    "Max Drawdown": s["Max Drawdown"],
                    "Handelsvolumen USD": s["Handelsvolumen USD"],
                    "Mittleres AGG-Gewicht": w["target_AGG"].mean(),
                })
    return pd.DataFrame(rows)


def subperiods(results: dict, periods=(("2016", "2020"), ("2021", "2025"))) -> pd.DataFrame:
    rows = []
    for a, b in periods:
        for name, r in results.items():
            m = r.monthly.loc[a:b]
            ex = m["net_return"] - m["rf"]
            rows.append({
                "Zeitraum": f"{a}-{b}", "Strategie": name,
                "Sharpe Ratio": np.sqrt(12) * ex.mean() / ex.std(ddof=1),
                "Rendite p.a.": (1 + m["net_return"]).prod() ** (12 / len(m)) - 1,
                "Volatilitaet p.a.": m["net_return"].std(ddof=1) * np.sqrt(12),
            })
    return pd.DataFrame(rows)


def sharpe_difference_test(res_a: bt.BacktestResult, res_b: bt.BacktestResult) -> dict:
    """Jobson-Korkie-Test mit Korrektur nach Memmel (2003).

    Prueft, ob sich die Sharpe Ratios zweier Strategien statistisch
    signifikant unterscheiden. Annahme: Monatsrenditen unabhaengig und
    normalverteilt, also nur eine Naeherung.
    """
    ea = res_a.monthly["net_return"] - res_a.monthly["rf"]
    eb = res_b.monthly["net_return"] - res_b.monthly["rf"]
    T = len(ea)
    sra, srb = ea.mean() / ea.std(ddof=1), eb.mean() / eb.std(ddof=1)
    rho = np.corrcoef(ea, eb)[0, 1]
    theta = (2 - 2 * rho + 0.5 * (sra**2 + srb**2 - 2 * sra * srb * rho**2)) / T
    z = (sra - srb) / np.sqrt(theta)
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return {"Strategie A": res_a.name, "Strategie B": res_b.name,
            "Sharpe A (p.a.)": sra * np.sqrt(12), "Sharpe B (p.a.)": srb * np.sqrt(12),
            "Korrelation": rho, "z-Wert": z, "p-Wert": p}


def return_contributions(res: bt.BacktestResult, rets: pd.DataFrame) -> pd.DataFrame:
    """Renditebeitrag je ETF und Monat: Gewicht zu Monatsbeginn x Monatsrendite.

    Die Summe ueber die ETFs ergibt die Bruttorendite des Monats (vor Kosten).
    """
    m = res.monthly
    w = m[[f"w_{a}" for a in ASSETS]].shift(1)
    w.iloc[0] = res.rebalances.iloc[0][[f"target_{a}" for a in ASSETS]].to_numpy(float)
    contrib = w.to_numpy() * rets.loc[m.index, ASSETS].to_numpy()
    return pd.DataFrame(contrib, index=m.index, columns=ASSETS)


def effective_holdings(res: bt.BacktestResult) -> float:
    """Durchschnittliche effektive Anzahl ETFs (1 / Summe der quadrierten Gewichte)."""
    w = res.rebalances[[f"target_{a}" for a in ASSETS]]
    return float((1 / (w ** 2).sum(axis=1)).mean())
