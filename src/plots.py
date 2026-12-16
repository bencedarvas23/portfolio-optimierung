"""Schritt 6: Grafiken (statische PNG-Dateien fuer README und Report)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import INITIAL_CAPITAL  # noqa: E402
from .data import ASSETS  # noqa: E402
from .metrics import drawdown  # noqa: E402

# Farben: feste Reihenfolge, Farbe gehoert zur Strategie bzw. zum ETF
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STRAT_COLORS = {
    "60/40": SERIES[0], "Gleichgewichtung": SERIES[1], "Minimum Variance": SERIES[2],
    "Maximum Sharpe": SERIES[3], "Risk Parity": SERIES[4],
}
ASSET_COLORS = dict(zip(ASSETS, SERIES))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SHADE = "#f1f1f1"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

STRESS = [("2020-01-31", "2020-04-30", "Covid 2020"), ("2022-01-31", "2022-10-31", "Zinswende 2022")]


def _shade_stress(ax, label=True):
    for a, b, text in STRESS:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=SHADE, zorder=0, lw=0)
        if label:
            ax.text(pd.Timestamp(a), 1.0, text, transform=ax.get_xaxis_transform(),
                    va="bottom", ha="left", fontsize=8, color=INK2)


def _with_start(wealth: pd.Series) -> pd.Series:
    start = wealth.index[0] - pd.offsets.MonthEnd(1)
    return pd.concat([pd.Series([INITIAL_CAPITAL], index=[start]), wealth])


def _end_labels(ax, ends: dict, fmt, min_gap: float):
    """Direkte Beschriftung am Linienende, mit Mindestabstand gegen Ueberlappung."""
    items = sorted(ends.items(), key=lambda kv: kv[1][1])
    placed = []
    for name, (x, y) in items:
        yy = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(yy)
        ax.plot([x], [y], "o", ms=4, color=STRAT_COLORS[name], zorder=5)
        ax.annotate(f"{name}  {fmt(y)}", xy=(x, y), xytext=(x + pd.Timedelta(days=60), yy),
                    textcoords="data", va="center", fontsize=9, color=INK)


def plot_wealth(results: dict, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    _shade_stress(ax)
    ends = {}
    for name, r in results.items():
        w = _with_start(r.monthly["wealth"])
        ax.plot(w.index, w.values, color=STRAT_COLORS[name], lw=2, label=name)
        ends[name] = (w.index[-1], w.values[-1])
    _end_labels(ax, ends, lambda v: f"{v/1000:,.0f}k".replace(",", "'"), min_gap=7000)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k".replace(",", "'")))
    ax.set_ylabel("Vermögen in USD (nach Kosten)")
    ax.set_title("Vermögensentwicklung von 100'000 USD, Jan. 2016 bis Dez. 2025", pad=18)
    # Keine Legende: jede Linie ist am Ende direkt beschriftet
    ax.set_xlim(pd.Timestamp("2015-09-30"), pd.Timestamp("2028-03-31"))
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2016, 2027, 2)])
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.savefig(path)
    plt.close(fig)


def plot_drawdowns(results: dict, path: Path):
    names = list(results)
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 9), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        dd = drawdown(results[name].monthly["wealth"])
        dd = pd.concat([pd.Series([0.0], index=[dd.index[0] - pd.offsets.MonthEnd(1)]), dd])
        _shade_stress(ax, label=(ax is axes[0]))
        ax.fill_between(dd.index, dd.values, 0, color=STRAT_COLORS[name], alpha=0.35, lw=0)
        ax.plot(dd.index, dd.values, color=STRAT_COLORS[name], lw=1.5)
        i = dd.values.argmin()
        ax.annotate(f"{dd.values[i]:.1%}", xy=(dd.index[i], dd.values[i]), xytext=(6, -2),
                    textcoords="offset points", fontsize=8.5, color=INK, va="top")
        ax.set_title(name, fontsize=10, pad=4)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylim(-0.27, 0.02)
    fig.suptitle("Drawdown: Verlust seit dem letzten Höchststand (Monatsendwerte)",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_weights(results: dict, names: list[str], path: Path):
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 8.5), sharex=True)
    for ax, name in zip(axes, names):
        reb = results[name].rebalances
        w = reb[[f"target_{a}" for a in ASSETS]].to_numpy().T
        # Zielgewichte gelten ab dem Handelstermin bis zur naechsten Umschichtung
        x = list(reb.index) + [pd.Timestamp("2025-12-31")]
        w = np.concatenate([w, w[:, -1:]], axis=1)
        ax.stackplot(x, w, colors=[ASSET_COLORS[a] for a in ASSETS], step="post",
                     edgecolor="white", linewidth=1.0, labels=ASSETS)
        ax.set_ylim(0, 1)
        ax.set_title(name, fontsize=10, pad=4)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.grid(False)
    axes[0].legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.15), fontsize=9)
    fig.suptitle("Zielgewichte je Quartal der drei Optimierungen",
                 x=0.06, y=1.0, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_frontier(frontier: pd.DataFrame, points: dict, path: Path):
    """points: Name -> (Volatilitaet p.a., erwartete Rendite p.a.) zum ersten Termin."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(frontier["vol_ann"], frontier["ret_ann"], color=INK2, lw=2, zorder=2)
    ax.annotate("Efficient Frontier\n(max. 60 % je ETF)", xy=(frontier["vol_ann"].iloc[-1],
                frontier["ret_ann"].iloc[-1]), xytext=(-10, 8), textcoords="offset points",
                ha="right", fontsize=8.5, color=INK2)
    offsets = {"60/40": (8, -12), "Gleichgewichtung": (8, -4), "Minimum Variance": (8, -12),
               "Maximum Sharpe": (-8, 8), "Risk Parity": (8, 4)}
    for name, (v, r) in points.items():
        ax.plot(v, r, "o", ms=9, color=STRAT_COLORS[name], mec="white", mew=2, zorder=4)
        dx, dy = offsets.get(name, (8, 0))
        ax.annotate(name, xy=(v, r), xytext=(dx, dy), textcoords="offset points",
                    fontsize=9, color=INK, ha="right" if dx < 0 else "left")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Geschätzte Volatilität p.a.")
    ax.set_ylabel("Geschätzte Rendite p.a. (arithmetisch)")
    ax.grid(True, axis="both")
    ax.set_title("Erwartung zum ersten Entscheidungstermin (Dez. 2015)\n"
                 "Schätzung aus Dez. 2012 bis Nov. 2015", pad=10)
    fig.savefig(path)
    plt.close(fig)


def plot_est_vs_real(evr: pd.DataFrame, title: str, color: str, path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    lim = max(evr.abs().max().max() * 1.1, 0.05)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=1, zorder=1)
    ax.annotate("perfekte Prognose", xy=(lim * 0.55, lim * 0.55), xytext=(-6, 6),
                textcoords="offset points", rotation=45, fontsize=8, color=INK2, ha="center")
    ax.scatter(evr["geschaetzt_quartal"], evr["realisiert_quartal"], s=46, color=color,
               edgecolor="white", linewidth=1.5, zorder=3)
    corr = evr.corr().iloc[0, 1]
    ax.text(0.02, 0.98, f"Korrelation: {corr:.2f}\n{len(evr)} Quartale", transform=ax.transAxes,
            va="top", fontsize=9, color=INK)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Geschätzte Quartalsrendite (aus 36 Monaten Historie)")
    ax.set_ylabel("Realisierte Quartalsrendite (vor Kosten)")
    ax.grid(True, axis="both")
    ax.set_title(title, pad=10)
    fig.savefig(path)
    plt.close(fig)
