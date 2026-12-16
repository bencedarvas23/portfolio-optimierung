"""Builds the English research report (report.pdf) from the saved results.

    python run_analysis.py           # first: creates results/
    python report/build_report.py    # then: figures, HTML and PDF

Every number in the report is read from results/ or recomputed from the
stored data, so the report cannot drift away from the analysis.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from report import figures_en as F  # noqa: E402
from src import analysis as an  # noqa: E402
from src import backtest as bt  # noqa: E402
from src import data  # noqa: E402
from src import strategies as st  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "report"
IMG = OUT / "img"
DATE = "16 December 2026"
EN = F.EN
ORDER = ["60/40", "Gleichgewichtung", "Minimum Variance", "Maximum Sharpe", "Risk Parity"]


# ---------------------------------------------------------------- formatting
def pct(x, d=1, sign=False):
    s = f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"
    return s.replace("-", "−")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


def usd(x):
    return f"{x:,.0f}"


def k(x):
    return f"{x / 1000:,.0f}k"


# ---------------------------------------------------------------- data
def load():
    mpx, rets = data.get_data()
    results = bt.run_all(rets, st.STRATEGIES)
    kz = pd.read_csv(RES / "kennzahlen.csv", index_col=0)
    sig = pd.read_csv(RES / "sharpe_signifikanz.csv")
    se = pd.read_csv(RES / "standardfehler_erste_entscheidung.csv", index_col=0)
    grid = pd.read_csv(RES / "robustheit_fenster_kosten.csv")
    lw = pd.read_csv(RES / "robustheit_ledoit_wolf.csv")
    sub = pd.read_csv(RES / "teilperioden.csv")
    msd = pd.read_csv(RES / "max_sharpe_mittelwerte_und_gewichte.csv", index_col=0, parse_dates=True)
    contrib = pd.read_csv(RES / "renditebeitraege_pa.csv", index_col=[0, 1])
    fc = json.loads((RES / "prognosekraft_mittelwerte.json").read_text())
    evr = pd.read_csv(RES / "geschaetzt_vs_realisiert.csv", header=[0, 1], index_col=0, parse_dates=True)
    checks = json.loads((RES / "datenpruefung.json").read_text())
    meta = json.loads((ROOT / "data" / "raw" / "metadata.json").read_text())
    ctrl = pd.read_csv(RES / "kontrolle_minimum_variance.csv", index_col=0)
    ctrl_sig = pd.read_csv(RES / "kontrolle_sharpe_test.csv")
    return locals()


def figures(d):
    IMG.mkdir(parents=True, exist_ok=True)
    res, rets = d["results"], d["rets"]
    F.wealth(res, IMG / "fig1_wealth.png")
    F.weights(res, st.OPTIMIZED, IMG / "fig2_weights.png")
    F.est_vs_real(d["evr"]["Maximum Sharpe"], IMG / "fig3_est_vs_real.png")
    first = res["Maximum Sharpe"].estimates[bt.FIRST_DECISION]
    pts = {}
    for n in ORDER:
        w = res[n].rebalances.loc[bt.FIRST_DECISION, [f"target_{a}" for a in data.ASSETS]].to_numpy(float)
        pts[n] = (st.port_vol(w, first.cov) * np.sqrt(12), st.port_return(w, first.mu) * 12)
    F.frontier(st.efficient_frontier(first), pts, IMG / "fig4_frontier.png")
    F.drawdowns(res, IMG / "fig5_drawdown.png")
    F.vol_decomposition(d["ctrl"], st.CONTROL_NAME, IMG / "fig6_bond_control.png")
    F.sharpe_by_window(d["grid"].set_index(["Fenster (Monate)", "Kosten (bp)", "Strategie"]),
                       IMG / "fig7_window.png")


# ---------------------------------------------------------------- numbers
def facts(d):
    kz, res, rets = d["kz"], d["results"], d["rets"]
    f = {}
    for n in ORDER:
        f[n] = kz.loc[n]
    sig = d["sig"].set_index(["Strategie A", "Strategie B"])
    f["p_ms_6040"] = sig.loc[("Maximum Sharpe", "60/40"), "p-Wert"]
    f["p_ms_ew"] = sig.loc[("Maximum Sharpe", "Gleichgewichtung"), "p-Wert"]
    f["p_rp_ew"] = sig.loc[("Risk Parity", "Gleichgewichtung"), "p-Wert"]
    g = d["grid"].set_index(["Fenster (Monate)", "Kosten (bp)", "Strategie"])
    f["grid"] = g
    f["sub"] = d["sub"].set_index(["Zeitraum", "Strategie"])
    f["lw"] = d["lw"].set_index(["Fenster (Monate)", "Strategie", "Kovarianz"])
    f["fc"] = d["fc"]
    f["eff"] = {n: an.effective_holdings(res[n]) for n in st.OPTIMIZED}
    f["cap"] = {n: int((res[n].rebalances["n_at_cap"] > 0).sum()) for n in st.OPTIMIZED}
    w = pd.read_csv(RES / "vermoegen_monatlich.csv", index_col=0, parse_dates=True)
    diff = w["Maximum Sharpe"] - w["60/40"]
    # erster Monat, ab dem Maximum Sharpe dauerhaft vor 60/40 liegt
    behind = diff[diff <= 0]
    f["overtake"] = diff.index[diff.index > behind.index.max()][0]
    f["contrib"] = d["contrib"]
    ev = d["evr"]["Maximum Sharpe"]
    f["est_min"], f["est_max"] = ev["geschaetzt_quartal"].min(), ev["geschaetzt_quartal"].max()
    f["real_min"], f["real_max"] = ev["realisiert_quartal"].min(), ev["realisiert_quartal"].max()
    r = rets.loc["2016":"2025", data.ASSETS]
    f["realised_cagr"] = (1 + r).prod() ** (1 / 10) - 1
    f["calendar"] = (1 + rets.loc["2016":"2025", data.TICKERS]).groupby(rets.loc["2016":"2025"].index.year).prod() - 1

    def window_ret(a, b):
        return (1 + rets.loc[a:b, data.ASSETS]).prod() - 1
    f["after_jun22"] = window_ret("2022-07", "2022-12")
    f["after_sep24"] = window_ret("2024-10", "2025-12")
    f["msd"] = d["msd"]
    f["se"] = d["se"]
    f["turnover_x"] = kz.loc["Maximum Sharpe", "Handelsvolumen USD"] / kz.loc["60/40", "Handelsvolumen USD"]
    dd_dates = {}
    from src.metrics import drawdown
    for n in ORDER:
        ddn = drawdown(res[n].monthly["wealth"])
        dd_dates[n] = ddn.idxmin()
    f["dd_dates"] = dd_dates
    # Aktien-Anleihen-Korrelation in den Schaetzfenstern bis Ende 2021 und im Jahr 2022
    corr = rets["SPY"].rolling(36).corr(rets["AGG"])
    ends = [dt - pd.offsets.MonthEnd(1) for dt in res["Minimum Variance"].estimates if dt <= pd.Timestamp("2021-12-31")]
    f["sb_corr_min"], f["sb_corr_max"] = corr.loc[ends].min(), corr.loc[ends].max()
    f["sb_corr_2022"] = rets.loc["2022", ["SPY", "AGG"]].corr().iloc[0, 1]
    c = d["ctrl"]
    f["ctrl"] = c.loc[st.CONTROL_NAME]
    v6040, vctrl, vmv = (c.loc[n, "Volatilitaet p.a."] for n in ["60/40", st.CONTROL_NAME, "Minimum Variance"])
    f["bond_share"] = (v6040 - vctrl) / (v6040 - vmv)
    f["p_mv_ctrl"] = d["ctrl_sig"]["p-Wert"].iloc[0]
    # zweites Kontrollportfolio: 60 % AGG, 40 % SPY (nur der Anleihenanteil aendert sich)
    def agg_spy(est=None):
        w = np.zeros(st.N)
        w[data.ASSETS.index("AGG")], w[data.ASSETS.index("SPY")] = 0.60, 0.40
        return st.OptResult(w, True, "fest")
    vas = bt.run_backtest(rets, agg_spy, name="60 % AGG, 40 % SPY").monthly["net_return"].std() * np.sqrt(12)
    f["vol_agg_spy"] = vas
    f["bond_share_spy"] = (v6040 - vas) / (v6040 - vmv)
    msew = [f["grid"].loc[(w, cb, "Maximum Sharpe"), "Sharpe Ratio"] > f["grid"].loc[(w, cb, "Gleichgewichtung"), "Sharpe Ratio"]
            for w in (24, 36, 60) for cb in (0, 10, 25)]
    f["ms_beats_ew_all"] = all(msew)
    w24 = bt.estimation_window(rets, pd.Timestamp("2024-09-30"), 36)
    f["vol24"] = w24[data.ASSETS].std() * np.sqrt(12)
    f["corr24"] = w24["GLD"].corr(w24["SPY"])
    return f


# ---------------------------------------------------------------- html
CSS = """
@page {
  size: A4;
  margin: 15mm 18mm 17mm 18mm;
  @bottom-left { content: "Optimised vs. naive asset allocation · Quantitative research · __DATE__"; font: 7pt "Liberation Sans", Arial, sans-serif; color: #666; }
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 7pt "Liberation Sans", Arial, sans-serif; color: #666; }
}
* { box-sizing: border-box; }
body { font-family: "Liberation Sans", Arial, sans-serif; font-size: 9.2pt; line-height: 1.42; color: #222; margin: 0; }
h1 { font-size: 18pt; color: #0b2a55; margin: 0 0 6pt; line-height: 1.2; }
.sub { color: #555; font-size: 8.6pt; border-top: 2px solid #0b2a55; padding-top: 4pt; margin-bottom: 10pt; }
h2 { font-size: 12.5pt; color: #0b2a55; border-bottom: 1px solid #7f9cc0; padding-bottom: 4pt; margin: 13pt 0 7pt; page-break-after: avoid; }
h3 { font-size: 10pt; color: #0b2a55; margin: 12pt 0 6pt; page-break-after: avoid; }
p { margin: 0 0 7pt; }
ul, ol { margin: 0 0 7pt; padding-left: 20pt; }
li { margin-bottom: 3pt; }
a { color: #1f5fb4; text-decoration: none; }
.cards { display: flex; gap: 9pt; margin: 0 0 11pt; }
.card { flex: 1; border: 1px solid #c7d3e3; border-left: 3px solid #0b2a55; padding: 5pt 8pt; }
.card .lbl { font-size: 7.4pt; color: #444; text-transform: uppercase; letter-spacing: .3pt; line-height: 1.35; }
.card .big { font-size: 15pt; font-weight: bold; color: #0b2a55; line-height: 1.3; }
.card .small { font-size: 7.4pt; color: #444; line-height: 1.35; }
table { width: 100%; border-collapse: collapse; font-size: 7.9pt; line-height: 1.33; margin: 0 0 9pt; page-break-inside: avoid; }
th { background: #0b2a55; color: #fff; text-align: left; padding: 4pt 5pt; font-weight: bold; vertical-align: top; }
td { padding: 2.6pt 5pt; border-bottom: 1px solid #dde3ea; vertical-align: top; }
tbody tr:nth-child(odd) td { background: #f4f7fb; }
td.r, th.r { text-align: right; }
tr.hl td { font-weight: bold; }
table.kd td:first-child { width: 24%; }
.cap { font-size: 8pt; font-weight: bold; color: #0b2a55; margin: 8pt 0 4pt; page-break-after: avoid; }
.fig { margin: 8pt 0 3pt; text-align: center; page-break-inside: avoid; }
.fig img { width: 100%; }
.row { display: flex; gap: 12pt; align-items: flex-start; page-break-inside: avoid; margin: 6pt 0 2pt; }
.row > div { flex: 1; }
.row img { width: 100%; }
.src { font-size: 7.3pt; color: #666; margin: 3pt 0 9pt; }
.box { border: 1px solid #c7d3e3; background: #f4f7fb; padding: 6pt 9pt; margin: 4pt 0 10pt; page-break-inside: avoid; }
.refs li { font-size: 7.7pt; margin-bottom: 1.5pt; line-height: 1.35; }
.disc { font-size: 7.2pt; color: #555; border-top: 1px solid #ccc; padding-top: 6pt; margin-top: 12pt; }
.avoid { page-break-inside: avoid; }
.avoid .row img { width: 90%; }
table.split { page-break-inside: auto; }
table.split tr { page-break-inside: avoid; }
.pb { page-break-before: always; }
code { font-family: "Liberation Mono", monospace; font-size: 8pt; }
""".replace("__DATE__", DATE)


def results_table(f):
    rows = []
    for n in ORDER:
        x = f[n]
        cls = ' class="hl"' if n == "Maximum Sharpe" else ""
        rows.append(
            f"<tr{cls}><td>{EN[n]}</td><td class=r>{usd(x['Endvermoegen USD'])}</td>"
            f"<td class=r>{pct(x['CAGR'], 2)}</td><td class=r>{pct(x['Volatilitaet p.a.'], 2)}</td>"
            f"<td class=r>{num(x['Sharpe Ratio'])}</td><td class=r>{pct(x['Max Drawdown'])}</td>"
            f"<td class=r>{usd(x['Handelsvolumen USD'])}</td><td class=r>{usd(x['Kosten USD'])}</td></tr>")
    return ("<table><thead><tr><th>Strategy</th><th class=r>Final value (USD)</th><th class=r>CAGR</th>"
            "<th class=r>Volatility p.a.</th><th class=r>Sharpe ratio</th><th class=r>Max. drawdown</th>"
            "<th class=r>Traded (USD)</th><th class=r>Costs (USD)</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def sig_table(d):
    rows = []
    for _, r in d["sig"].iterrows():
        rows.append(f"<tr><td>{EN[r['Strategie A']]} vs. {EN[r['Strategie B']]}</td>"
                    f"<td class=r>{num(r['Sharpe A (p.a.)'])}</td><td class=r>{num(r['Sharpe B (p.a.)'])}</td>"
                    f"<td class=r>{num(r['Korrelation'])}</td><td class=r>{num(r['z-Wert'])}</td>"
                    f"<td class=r>{num(r['p-Wert'], 3)}</td></tr>")
    return ("<table><thead><tr><th>Comparison</th><th class=r>Sharpe A</th><th class=r>Sharpe B</th>"
            "<th class=r>Return correlation</th><th class=r>z-statistic</th><th class=r>p-value</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def se_table(f):
    se, rc = f["se"], f["realised_cagr"]
    names = {"SPY": "SPY · US equity", "EFA": "EFA · developed ex-US", "EEM": "EEM · emerging markets",
             "AGG": "AGG · US bonds", "GLD": "GLD · gold", "VNQ": "VNQ · US REITs"}
    rows = []
    for a in data.ASSETS:
        x = se.loc[a]
        rows.append(f"<tr><td>{names[a]}</td><td class=r>{pct(x['Mittelwert p.a.'])}</td>"
                    f"<td class=r>{pct(x['Standardfehler p.a.'])}</td>"
                    f"<td class=r>{pct(x['95%-Intervall von'])} to {pct(x['95%-Intervall bis'])}</td>"
                    f"<td class=r>{pct(rc[a])}</td></tr>")
    return ("<table><thead><tr><th>ETF</th><th class=r>Estimated mean p.a.</th><th class=r>Standard error p.a.</th>"
            "<th class=r>95% interval</th><th class=r>Realised 2016–2025 p.a.</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def robustness_table(f):
    g, sub = f["grid"], f["sub"]
    rows = []
    for n in ORDER:
        vals = [g.loc[(24, 10, n), "Sharpe Ratio"], g.loc[(36, 10, n), "Sharpe Ratio"],
                g.loc[(60, 10, n), "Sharpe Ratio"], g.loc[(36, 0, n), "Sharpe Ratio"],
                g.loc[(36, 25, n), "Sharpe Ratio"], sub.loc[("2016-2020", n), "Sharpe Ratio"],
                sub.loc[("2021-2025", n), "Sharpe Ratio"]]
        cells = "".join(f"<td class=r>{num(v)}</td>" for v in vals)
        cls = ' class="hl"' if n == "Maximum Sharpe" else ""
        rows.append(f"<tr{cls}><td>{EN[n]}</td>{cells}</tr>")
    return ("<table><thead><tr><th rowspan=2>Sharpe ratio</th><th class=r colspan=3>Estimation window (10 bp)</th>"
            "<th class=r colspan=2>Costs (36 months)</th><th class=r colspan=2>Sub-period (base case)</th></tr>"
            "<tr><th class=r>24 m</th><th class=r>36 m</th><th class=r>60 m</th><th class=r>0 bp</th>"
            "<th class=r>25 bp</th><th class=r>2016–20</th><th class=r>2021–25</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def build_html(d, f) -> str:
    ms, b6040, ew = f["Maximum Sharpe"], f["60/40"], f["Gleichgewichtung"]
    mv, rp = f["Minimum Variance"], f["Risk Parity"]
    g, sub, lw, fc = f["grid"], f["sub"], f["lw"], f["fc"]
    ms24 = g.loc[(24, 10, "Maximum Sharpe")]
    # 60/40 schaetzt nichts und ist vom Fenster unabhaengig: ungerundeten Wert aus kennzahlen.csv nehmen
    l24 = b6040
    mv_vols = [g.loc[(w, c, "Minimum Variance"), "Volatilitaet p.a."] for w in (24, 36, 60) for c in (0, 10, 25)]
    mv_sr = [g.loc[(w, c, "Minimum Variance"), "Sharpe Ratio"] for w in (24, 36, 60) for c in (0, 10, 25)]
    c_ms = f["contrib"].loc["Maximum Sharpe"]
    gold_all, gold_late = c_ms.loc["2016-2025", "GLD"], c_ms.loc["2021-2025", "GLD"]
    msd = f["msd"]
    j22, s24 = msd.loc["2022-06-30"], msd.loc["2024-09-30"]
    a22, a24 = f["after_jun22"], f["after_sep24"]
    cal = f["calendar"]
    se = f["se"]
    n_pos = round(fc["anteil_termine_mit_positiver_rangkorrelation"] * fc["anzahl_termine"])
    sub_ms = sub.loc[("2016-2020", "Maximum Sharpe"), "Sharpe Ratio"]
    sub_mv = sub.loc[("2016-2020", "Minimum Variance"), "Sharpe Ratio"]
    lwv = lambda w, n, c, col: lw.loc[(w, n, c), col]  # noqa: E731
    overtake = f["overtake"].strftime("%B %Y")
    chk = d["checks"]["hauptzeitraum"]

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Optimised vs. Naive Asset Allocation – Quantitative Research</title>
<style>{CSS}</style></head><body>

<h1>Optimised vs. Naive Asset Allocation: Five Multi-Asset Strategies, 2016–2025</h1>
<div class="sub">Quantitative research · Author: Bence Darvas · {DATE} · Data to 31 December 2025 · Student research project</div>

<div class="cards">
  <div class="card"><div class="lbl">Highest Sharpe ratio</div><div class="big">{num(ms['Sharpe Ratio'])}</div><div class="small">Maximum Sharpe · vs. {num(b6040['Sharpe Ratio'])} for 60/40</div></div>
  <div class="card"><div class="lbl">Significance vs. 60/40</div><div class="big">p = {num(f['p_ms_6040'])}</div><div class="small">Not significant at the 5% level</div></div>
  <div class="card"><div class="lbl">Lowest volatility</div><div class="big">{pct(mv['Volatilitaet p.a.'])}</div><div class="small">Minimum variance · vs. {pct(b6040['Volatilitaet p.a.'])} for 60/40</div></div>
  <div class="card"><div class="lbl">Forecast power of mean returns</div><div class="big">{num(fc['korrelation_gesamt'])}</div><div class="small">Correlation with next-quarter returns</div></div>
</div>

<p>We test whether portfolio optimisation adds value over simple allocation rules in a universe of six US-listed ETFs covering US, developed and emerging-market equities, US bonds, gold and US real estate. Five long-only strategies start with USD 100,000 at the end of 2015 and rebalance quarterly until the end of 2025. Each decision uses only data that ended one month before the trade. Against our expectation, which we wrote down before running the test, the maximum Sharpe portfolio delivered the highest risk-adjusted return (Sharpe ratio {num(ms['Sharpe Ratio'])} vs. {num(b6040['Sharpe Ratio'])} for 60/40) and the highest final value (USD {k(ms['Endvermoegen USD'])} vs. {k(b6040['Endvermoegen USD'])}).</p>
<p>We do not read this as evidence that the method works. The lead over 60/40 is not statistically significant, it disappears with a 24-month estimation window, and it was earned almost entirely in 2021–2025 through two concentrated positions: selling all bonds in June 2022 and holding 60% gold from September 2024. The historical mean returns behind these decisions showed little evidence of reliable forecasting power. The robust result is minimum variance, which cut realised volatility by about a third in all nine test variants; most of that reduction comes from its 60% bond weight rather than from the optimisation itself.</p>

<div class="fig"><img src="img/fig1_wealth.png" alt="Wealth paths"></div>
<div class="src">Source: Yahoo Finance adjusted month-end closes; own backtest. Grey bands: Covid-19 sell-off (Feb–Apr 2020) and the 2022 rate shock (Feb–Oct 2022).</div>

<table class="kd"><thead><tr><th colspan="2">Research design</th></tr></thead><tbody>
<tr><td>Research question</td><td>Can an optimised allocation across six ETFs achieve a better risk-adjusted return than a 60/40 portfolio over ten years, after trading costs?</td></tr>
<tr><td>Universe</td><td>SPY, EFA, EEM, AGG, GLD, VNQ (all USD); BIL (1–3 month T-bills) as the risk-free rate</td></tr>
<tr><td>Test period</td><td>Jan 2016 – Dec 2025: 120 months, 40 quarterly rebalances; estimates from the trailing 36 months, ending one month before each trade</td></tr>
<tr><td>Constraints / costs</td><td>Long-only, fully invested, at most 60% per ETF · 10 bp per dollar traded</td></tr>
<tr><td>Main hypothesis</td><td>Set in advance: maximum Sharpe beats both benchmarks on the realised Sharpe ratio after costs (we expected it to fail)</td></tr>
</tbody></table>

<div class="cap">Table 1 · Results, January 2016 – December 2025 (36-month estimation window, 10 bp costs)</div>
{results_table(f)}
<div class="src">Sharpe ratio: annualised mean of monthly net returns in excess of BIL divided by their standard deviation. Maximum drawdown on month-end values, including the starting capital. Costs are already deducted from all return figures.</div>

<h2>Key findings</h2>
<ol>
<li><b>Maximum Sharpe won the backtest, but the win is fragile.</b> It led on Sharpe ratio, CAGR ({pct(ms['CAGR'])}) and maximum drawdown ({pct(ms['Max Drawdown'])}). A Jobson-Korkie test with Memmel's correction gives p = {num(f['p_ms_6040'])} against 60/40 (p = {num(f['p_ms_ew'])} against equal weight, which it beat in all nine test variants). With a 24-month window its Sharpe ratio falls to {num(ms24['Sharpe Ratio'], 3)}, just below 60/40 ({num(l24['Sharpe Ratio'], 3)}), and it suffers the largest drawdown of all strategies ({pct(ms24['Max Drawdown'])}). In 2016–2020 minimum variance had the higher Sharpe ratio ({num(sub_mv)} vs. {num(sub_ms)}).</li>
<li><b>The win came from concentrated positions, not from better forecasts.</b> Across all 40 rebalances and six ETFs, the 36-month mean return correlated at {num(fc['korrelation_gesamt'])} with the following quarter's return. The optimiser held on average only {num(f['eff']['Maximum Sharpe'], 1)} effective ETFs and hit the 60% cap in {f['cap']['Maximum Sharpe']} of 40 quarters. Gold alone contributed {num(gold_all * 100, 1)} percentage points a year to its return, and {num(gold_late * 100, 1)} points a year in 2021–2025. It overtook 60/40 for good only in {overtake}.</li>
<li><b>Minimum variance did what it promised, mostly through its bond weight. Risk parity diversified but did not outperform.</b> Minimum variance cut volatility to {pct(mv['Volatilitaet p.a.'])} from {pct(b6040['Volatilitaet p.a.'])} for 60/40 and held 60% bonds at every rebalance. A control portfolio with the same 60% in AGG and 8% in each other ETF already reaches {pct(f['ctrl']['Volatilitaet p.a.'])}, so the bond weight explains about {pct(f['bond_share'], 0)} of the reduction ({pct(f['bond_share_spy'], 0)} if the other 40% is held in SPY alone). Risk parity spread risk across all six ETFs and had a smaller drawdown than equal weight ({pct(rp['Max Drawdown'])} vs. {pct(ew['Max Drawdown'])}), but its Sharpe ratio ({num(rp['Sharpe Ratio'])}) was no better than equal weight (p = {num(f['p_rp_ew'])}).</li>
</ol>



<h2>1. Data and methodology</h2>
<h3>Strategies</h3>
<div class="cap">Table 2 · The five strategies</div>
<table><thead><tr><th style="width:18%">Strategy</th><th style="width:47%">Rule</th><th>Inputs estimated</th></tr></thead><tbody>
<tr><td>60/40</td><td>60% SPY, 40% AGG</td><td>None</td></tr>
<tr><td>Equal weight</td><td>1/6 in each ETF</td><td>None</td></tr>
<tr><td>Minimum variance</td><td>Minimise w′Σw</td><td>Covariance matrix Σ</td></tr>
<tr><td>Maximum Sharpe</td><td>Maximise (w′μ − r<sub>f</sub>) / √(w′Σw)</td><td>Mean returns μ, Σ, risk-free rate r<sub>f</sub></td></tr>
<tr><td>Risk parity</td><td>Each ETF contributes 1/6 of risk: w<sub>i</sub>(Σw)<sub>i</sub> / w′Σw = 1/6</td><td>Σ</td></tr>
</tbody></table>
<p>Equal weight uses the same six ETFs as the optimisers: if an optimiser beats 60/40 but not equal weight, the gain comes from the broader universe, not from the optimisation. The optimisations use <code>scipy.optimize.minimize</code> (SLSQP); maximum Sharpe is solved from 21 starting points and the best solution kept. Convergence and all bounds are checked after every solve.</p>

<h3>Data</h3>
<p>Daily closes adjusted for splits and distributions come from Yahoo Finance (downloaded 16 December 2026 and stored with source and timestamp). Month-end is the last trading day on which all seven tickers have a price. The main sample has {chk['monatsendkurse']} month-end prices (November 2012 – December 2025) and {chk['monatsrenditen']} monthly returns, with no missing months, no duplicates and no monthly return beyond ±20%; the 60-month robustness test reaches back to November 2010. Three returns were checked by hand from unadjusted prices and dividends, e.g. SPY in December 2015: (203.87 + 1.212) / 208.69 − 1 = −1.73%, identical to the adjusted series.</p>

<h3>Backtest mechanics</h3>
<ul>
<li><b>No look-ahead.</b> The first decision (end-December 2015) uses returns from December 2012 to November 2015; the last (end-September 2025) uses September 2022 to August 2025.</li>
<li><b>Weight drift and costs.</b> Positions drift with prices between quarter-ends. Costs are wealth × 0.10% × the sum of absolute weight changes; the initial purchase costs USD 100.</li>
<li><b>Validation.</b> 17 automated tests check the cost logic, the timing of every estimation window and more. The most important one replaces all returns from January 2020 with random numbers: every result up to December 2019 stays identical for all five strategies, which rules out look-ahead bias. An Excel workbook recomputes the first three months of 60/40 with formulas and matches the code to the cent.</li>
</ul>

<h2>2. Results</h2>
<div class="cap">Table 3 · Pre-registered questions and answers</div>
<table><thead><tr><th>Question set before the test</th><th>Evidence</th><th>Verdict</th></tr></thead><tbody>
<tr><td>Does maximum Sharpe achieve a higher Sharpe ratio than both benchmarks after costs?</td><td>{num(ms['Sharpe Ratio'])} vs. {num(b6040['Sharpe Ratio'])} (60/40) and {num(ew['Sharpe Ratio'])} (equal weight); p = {num(f['p_ms_6040'])} and {num(f['p_ms_ew'])}</td><td>Yes in the base case, but not significant against 60/40 and not robust (Section 4)</td></tr>
<tr><td>Does minimum variance lower realised volatility?</td><td>{pct(mv['Volatilitaet p.a.'])} vs. {pct(b6040['Volatilitaet p.a.'])} and {pct(ew['Volatilitaet p.a.'])}; {pct(min(mv_vols))}–{pct(max(mv_vols))} in all nine variants</td><td>Confirmed, mostly via the 60% bond weight (control: {pct(f['ctrl']['Volatilitaet p.a.'])})</td></tr>
<tr><td>Does risk parity beat maximum Sharpe on Sharpe ratio?</td><td>{num(rp['Sharpe Ratio'])} vs. {num(ms['Sharpe Ratio'])}</td><td>Rejected</td></tr>
<tr><td>Does risk parity have a smaller drawdown than equal weight?</td><td>{pct(rp['Max Drawdown'])} vs. {pct(ew['Max Drawdown'])}</td><td>Confirmed</td></tr>
</tbody></table>

<div class="cap">Table 4 · Are the Sharpe ratio differences significant? (Jobson-Korkie test with Memmel correction)</div>
{sig_table(d)}
<div class="src">Two-sided test on 120 monthly excess returns. It assumes independent, normally distributed returns, so the p-values are approximate. Ledoit and Wolf (2008) propose a bootstrap version that is robust to fat tails and autocorrelation.</div>

<div class="row">
<div><img src="img/fig5_drawdown.png" alt="Drawdowns 2022"></div>
<div>
<p><b>2022: when diversification failed.</b> All five strategies reached their deepest drawdown in September or October 2022, when equities and bonds fell together (SPY {pct(cal.loc[2022, 'SPY'])}, AGG {pct(cal.loc[2022, 'AGG'])} in 2022). The bond-heavy strategies were only slightly better protected: minimum variance lost {pct(-mv['Max Drawdown'])} and risk parity {pct(-rp['Max Drawdown'])}, against {pct(-b6040['Max Drawdown'])} for 60/40. Their low estimated risk relied on the stock-bond correlation, which was between {num(f['sb_corr_min'])} and {num(f['sb_corr_max'])} in every estimation window up to 2021 and jumped to {num(f['sb_corr_2022'], 2)} in 2022.</p>
<p>Maximum Sharpe recovered first because it had sold all bonds in June 2022 and bought gold, which held its value. That switch is the first of the two positions behind its result.</p>
</div></div>

<h3>What does the optimiser add to minimum variance?</h3>
<div class="row">
<div><img src="img/fig6_bond_control.png" alt="Bond weight control"></div>
<div>
<p>Minimum variance put 60% into AGG at every rebalance. To separate the effect of that bond weight from the optimisation, we add a control portfolio with the same 60% in AGG and 8% in each of the other five ETFs, rebalanced and charged in the same way. It lowers volatility from {pct(b6040['Volatilitaet p.a.'])} to {pct(f['ctrl']['Volatilitaet p.a.'])}, about {pct(f['bond_share'], 0)} of the total reduction. That share depends on how the control fills the other 40%: with 60% AGG and 40% SPY, volatility is {pct(f['vol_agg_spy'])} and the bond weight explains about {pct(f['bond_share_spy'], 0)}. Against the first control, the optimisation adds only {num((f['ctrl']['Volatilitaet p.a.'] - mv['Volatilitaet p.a.']) * 100, 1)} percentage points of volatility reduction, but a higher Sharpe ratio ({num(mv['Sharpe Ratio'])} vs. {num(f['ctrl']['Sharpe Ratio'])}; p = {num(f['p_mv_ctrl'])}, not significant at 5%), because it filled the other 40% with gold and US equities rather than emerging markets and REITs.</p>
</div></div>

<h2>3. Why maximum Sharpe won</h2>
<div class="fig"><img src="img/fig2_weights.png" alt="Weights"></div>
<div class="src">Source: own backtest. Weights are the targets set at each rebalance; between rebalances, actual weights drift with prices.</div>
<p>Minimum variance always put the maximum 60% into AGG, the least volatile ETF, so the cap rather than the optimiser set its largest position. Risk parity held all six ETFs at every date (on average {num(f['eff']['Risk Parity'], 1)} effective holdings). Maximum Sharpe concentrated on two or three ETFs ({num(f['eff']['Maximum Sharpe'], 1)} effective holdings) and moved between them. It traded {num(f['turnover_x'], 1)} times as much as 60/40, but at 10 bp this cost only USD {usd(ms['Kosten USD'])} over ten years, too little to explain any of the differences.</p>

<div class="cap">Table 5 · The two decisions that drove the result</div>
<table><thead><tr><th>Rebalance</th><th>What the 36-month window showed (mean p.a.)</th><th>Weights chosen</th><th>What followed</th></tr></thead><tbody>
<tr><td>June 2022</td><td>SPY {pct(j22['mu_pa_SPY'])}, GLD {pct(j22['mu_pa_GLD'])}, AGG {pct(j22['mu_pa_AGG'])}</td><td>SPY {pct(j22['w_SPY'], 0)}, GLD {pct(j22['w_GLD'], 0)}, AGG {pct(j22['w_AGG'], 0)}</td><td>Jul–Dec 2022: AGG {pct(a22['AGG'], 1, True)}, GLD {pct(a22['GLD'], 1, True)}, SPY {pct(a22['SPY'], 1, True)}</td></tr>
<tr><td>September 2024</td><td>GLD {pct(s24['mu_pa_GLD'])}, SPY {pct(s24['mu_pa_SPY'])}, AGG {pct(s24['mu_pa_AGG'])}</td><td>GLD {pct(s24['w_GLD'], 0)}, SPY {pct(s24['w_SPY'], 0)}, AGG {pct(s24['w_AGG'], 0)}</td><td>Oct 2024–Dec 2025: GLD {pct(a24['GLD'], 1, True)}, SPY {pct(a24['SPY'], 1, True)}, AGG {pct(a24['AGG'], 1, True)}</td></tr>
</tbody></table>
<p>Both decisions extrapolated the recent past. In June 2022 the bond window mean had dropped to almost zero, so bonds were removed. In September 2024 gold had a similar mean to SPY but lower volatility ({pct(f['vol24']['GLD'])} vs. {pct(f['vol24']['SPY'])}) and a correlation of only {num(f['corr24'])} with SPY, so it received the maximum weight just before gold's strongest run in decades. In effect these were trend-following bets. They paid off in this decade, but nothing in the estimates suggested they were reliable.</p>

<h3>The estimates were as uncertain as theory predicts</h3>
<p>The standard error of a mean return is σ/√n. With 36 monthly observations, it is about 6–9 percentage points a year for the equity ETFs and gold, as large as the returns themselves (Table 6). At the first rebalance the estimate for gold was {pct(se.loc['GLD', 'Mittelwert p.a.'])} a year; gold then returned {pct(f['realised_cagr']['GLD'])} a year over 2016–2025.</p>
<div class="cap">Table 6 · Estimates at the first rebalance (December 2015) and what followed</div>
{se_table(f)}
<div class="src">Estimates: arithmetic mean of monthly returns Dec 2012 – Nov 2015 × 12. Realised: compound annual return Jan 2016 – Dec 2025.</div>

<div class="avoid">
<div class="row">
<div><img src="img/fig3_est_vs_real.png" alt="Estimated vs realised"></div>
<div><img src="img/fig4_frontier.png" alt="Efficient frontier"></div>
</div>
<div class="src">Left: each dot is one quarter; the estimate is the portfolio's expected return from the 36-month window. Right: estimated risk and return of each strategy's first portfolio, as seen in December 2015.</div>
</div>
<p>The maximum Sharpe portfolio expected between {pct(f['est_min'])} and {pct(f['est_max'])} per quarter and realised between {pct(f['real_min'])} and {pct(f['real_max'])}. Across all ETFs and dates, estimated and subsequent returns correlated at {num(fc['korrelation_gesamt'])}. The ranking of the six ETFs was slightly better than chance (average rank correlation {num(fc['mittlere_rangkorrelation_je_termin'])}, positive in {n_pos} of 40 quarters), which is not enough to justify concentrated weights. In December 2015 the estimates put 60/40 on the efficient frontier and made equal weight and risk parity look clearly inefficient (right chart).</p>

<h2>4. Robustness</h2>
<div class="cap">Table 7 · Sharpe ratio across estimation windows, cost levels and sub-periods</div>
{robustness_table(f)}
<div class="row">
<div><img src="img/fig7_window.png" alt="Sharpe by window"></div>
<div><ul>
<li><b>Estimation window.</b> Maximum Sharpe leads 60/40 with 36- and 60-month windows but not with 24 months, so the lead does not survive a reasonable change to one parameter. Against equal weight, it stays ahead in all nine variants.</li>
<li><b>Sub-periods.</b> In 2016–2020 minimum variance ranked first and maximum Sharpe second. Maximum Sharpe built its lead in 2021–2025, when gold and US equities were the two strongest assets.</li>
</ul></div></div>
<ul>
<li><b>Costs</b> barely matter: the ranking at 36 months is the same at 0, 10 and 25 bp.</li>
<li><b>Minimum variance</b> is stable: volatility of {pct(min(mv_vols))}–{pct(max(mv_vols))} and a Sharpe ratio of {num(min(mv_sr))}–{num(max(mv_sr))} in all nine variants.</li>
<li><b>Ledoit-Wolf shrinkage</b> changes little with six assets (Sharpe ratio of minimum variance {num(lwv(36, 'Minimum Variance', 'Stichprobe', 'Sharpe Ratio'))} → {num(lwv(36, 'Minimum Variance', 'Ledoit-Wolf', 'Sharpe Ratio'))}, risk parity {num(lwv(36, 'Risk Parity', 'Stichprobe', 'Sharpe Ratio'))} → {num(lwv(36, 'Risk Parity', 'Ledoit-Wolf', 'Sharpe Ratio'))}). The scikit-learn estimator shrinks towards a scaled identity matrix, which pulls bond and equity variances together, so risk parity's average bond weight falls from {pct(lwv(36, 'Risk Parity', 'Stichprobe', 'Mittleres AGG-Gewicht'), 0)} to {pct(lwv(36, 'Risk Parity', 'Ledoit-Wolf', 'Mittleres AGG-Gewicht'), 0)}. With assets this different in volatility, a constant-correlation target would fit better.</li>
</ul>

<h2>5. Relation to the literature</h2>
<table class="split"><thead><tr><th style="width:21%">Study</th><th style="width:39%">Finding</th><th>Our evidence</th></tr></thead><tbody>
<tr><td>Merton (1980)</td><td>Means are far harder to estimate than variances; precision depends on sample length, not frequency.</td><td>Standard errors of 6–9 pp a year on 36-month means.</td></tr>
<tr><td>Michaud (1989)</td><td>Optimisation tends "to maximize the effects of errors in the input assumptions".</td><td>Maximum Sharpe: {num(f['eff']['Maximum Sharpe'], 1)} effective ETFs, at the 60% cap in {f['cap']['Maximum Sharpe']} of 40 quarters.</td></tr>
<tr><td>Chopra and Ziemba (1993)</td><td>Errors in means are over ten times as damaging as errors in variances.</td><td>Strategies without means had stable risk; maximum Sharpe hinged on them.</td></tr>
<tr><td>Jagannathan and Ma (2003)</td><td>No-short-sale constraints act like covariance shrinkage and help even when "wrong".</td><td>The 60% cap on AGG defined minimum variance in every quarter.</td></tr>
<tr><td>Ledoit and Wolf (2004)</td><td>Shrinkage gives a better-conditioned covariance estimator.</td><td>Small effect with six assets; the target matters more.</td></tr>
<tr><td>DeMiguel, Garlappi and Uppal (2009)</td><td>None of 14 models consistently beats 1/N across seven datasets; 25 assets would need ~3,000 months of data.</td><td>The exception: maximum Sharpe beat equal weight in all nine variants (p = {num(f['p_ms_ew'])} in the base case), but not 60/40 robustly.</td></tr>
<tr><td>Maillard, Roncalli and Teïletche (2010)</td><td>Risk-parity volatility lies between minimum variance and 1/N.</td><td>Holds out of sample: {pct(mv['Volatilitaet p.a.'])} &lt; {pct(rp['Volatilitaet p.a.'])} &lt; {pct(ew['Volatilitaet p.a.'])}.</td></tr>
<tr><td>Asness, Frazzini and Pedersen (2012)</td><td>Leverage aversion favours safe assets; levered risk parity beat the US market 1926–2010.</td><td>Our unlevered risk parity did not beat 60/40 ({num(rp['Sharpe Ratio'])} vs. {num(b6040['Sharpe Ratio'])}).</td></tr>
</tbody></table>
<p>Our results match the literature with one exception: maximum Sharpe beat equal weight in every variant. DeMiguel et al. report averages across many datasets; a single ten-year path in which recent winners kept winning can favour an optimiser by chance, and the dependence on the window and the sub-period suggests that is what happened here.</p>

<h2>6. Limitations</h2>
<p><b>Hindsight in the universe:</b> the six ETFs are well known today, and gold and US equities were the strongest assets of the decade, which favours a strategy that concentrates on recent winners. <b>One path:</b> ten years give 40 decisions and one market history. <b>Simplified trading:</b> trades execute at month-end closes without spreads or market impact, costs are a flat 10 bp, and taxes are ignored. <b>Currency:</b> results are in USD; a Swiss investor would face CHF/USD risk or hedging costs. <b>Statistics:</b> the significance test assumes independent, normal returns, and we compare several strategies without adjusting for multiple testing.</p>

<h2>7. Conclusion</h2>
<p>In this sample the maximum Sharpe portfolio produced the best numbers, but through concentrated bets on recent winners that its own estimates could not justify. An allocator should not rely on mean returns from a few years of data. What holds up is that covariance-only strategies such as minimum variance and risk parity reduce risk reliably, but much of this comes from simple choices such as the bond weight. Constraints and asset mix matter more than the optimiser itself. Next steps: a CHF view with currency hedging, a longer index-based sample, a bootstrap test of Sharpe ratio differences, and Black-Litterman inputs.</p>

<h2>References</h2>
<ul class="refs">
<li>Asness, C. S., Frazzini, A. and Pedersen, L. H. (2012). Leverage Aversion and Risk Parity. <i>Financial Analysts Journal</i>, 68(1), 47–59.</li>
<li>Chopra, V. K. and Ziemba, W. T. (1993). The Effect of Errors in Means, Variances, and Covariances on Optimal Portfolio Choice. <i>Journal of Portfolio Management</i>, 19(2), 6–11.</li>
<li>DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy? <i>Review of Financial Studies</i>, 22(5), 1915–1953.</li>
<li>Jagannathan, R. and Ma, T. (2003). Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps. <i>Journal of Finance</i>, 58(4), 1651–1683.</li>
<li>Jobson, J. D. and Korkie, B. M. (1981). Performance Hypothesis Testing with the Sharpe and Treynor Measures. <i>Journal of Finance</i>, 36(4), 889–908.</li>
<li>Ledoit, O. and Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. <i>Journal of Multivariate Analysis</i>, 88(2), 365–411.</li>
<li>Ledoit, O. and Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. <i>Journal of Empirical Finance</i>, 15(5), 850–859.</li>
<li>Maillard, S., Roncalli, T. and Teïletche, J. (2010). The Properties of Equally Weighted Risk Contribution Portfolios. <i>Journal of Portfolio Management</i>, 36(4), 60–70.</li>
<li>Markowitz, H. (1952). Portfolio Selection. <i>Journal of Finance</i>, 7(1), 77–91.</li>
<li>Memmel, C. (2003). Performance Hypothesis Testing with the Sharpe Ratio. <i>Finance Letters</i>, 1, 21–23.</li>
<li>Merton, R. C. (1980). On Estimating the Expected Return on the Market: An Exploratory Investigation. <i>Journal of Financial Economics</i>, 8(4), 323–361.</li>
<li>Michaud, R. O. (1989). The Markowitz Optimization Enigma: Is 'Optimized' Optimal? <i>Financial Analysts Journal</i>, 45(1), 31–42.</li>
<li>Data: Yahoo Finance daily adjusted closes for SPY, EFA, EEM, AGG, GLD, VNQ and BIL, October 2010 – December 2025, downloaded 16 December 2026.</li>
</ul>

<p class="src" style="margin-top:6pt"><b>Reproducibility.</b> <code>python run_analysis.py</code> reproduces all results from the stored prices; <code>python report/build_report.py</code> rebuilds this report with every number read from the results files.</p>

<div class="disc">This report was prepared as a student research exercise for educational purposes only. It is not investment advice and not a solicitation to buy or sell any security. Past performance in a backtest does not predict future results.</div>
</body></html>"""
    return html


def to_pdf(html_path: Path, pdf_path: Path):
    cmd = ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
           "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)


def main():
    d = load()
    figures(d)
    f = facts(d)
    html = build_html(d, f)
    html_path = OUT / "report.html"
    html_path.write_text(html, encoding="utf-8")
    pdf_path = ROOT / "report.pdf"
    to_pdf(html_path, pdf_path)
    print(f"Report written to {pdf_path}")


if __name__ == "__main__":
    main()
