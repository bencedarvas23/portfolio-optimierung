"""English figures for the research report (A4 width, Novo-report style:
title and subtitle inside the image, recessive grid, direct labels)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import ASSETS  # noqa: E402
from src.plots import ASSET_COLORS, AXIS, GRID, INK, INK2, SHADE, STRAT_COLORS  # noqa: E402

EN = {"60/40": "60/40", "Gleichgewichtung": "Equal weight", "Minimum Variance": "Minimum variance",
      "Maximum Sharpe": "Maximum Sharpe", "Risk Parity": "Risk parity"}
ASSET_EN = {"SPY": "SPY (US equity)", "EFA": "EFA (developed ex-US)", "EEM": "EEM (emerging)",
            "AGG": "AGG (US bonds)", "GLD": "GLD (gold)", "VNQ": "VNQ (US REITs)"}

RC = {
    "font.family": "Liberation Sans", "font.size": 7.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 0, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.facecolor": "white",
}

STRESS = [("2020-01-31", "2020-04-30", "Covid-19"), ("2022-01-31", "2022-10-31", "2022 rate shock")]


def _title(fig, title, subtitle, y=0.985):
    fig.text(0.012, y, title, fontsize=9, fontweight="bold", color=INK, va="top")
    fig.text(0.012, y - 0.055 * (3.3 / fig.get_figheight()), subtitle, fontsize=7, color=INK2, va="top")


def _years(ax, last=2026):
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2016, last + 1, 2)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _with_start(wealth, initial=100_000.0):
    start = wealth.index[0] - pd.offsets.MonthEnd(1)
    return pd.concat([pd.Series([initial], index=[start]), wealth])


def wealth(results: dict, path: Path):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.7, 2.95))
        fig.subplots_adjust(left=0.075, right=0.80, top=0.82, bottom=0.085)
        for a, b, text in STRESS:
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=SHADE, lw=0, zorder=0)
            ax.text(pd.Timestamp(a), 1.0, text, transform=ax.get_xaxis_transform(),
                    va="bottom", ha="left", fontsize=6.3, color=INK2)
        ends = []
        for name, r in results.items():
            w = _with_start(r.monthly["wealth"])
            ax.plot(w.index, w.values, color=STRAT_COLORS[name], lw=1.4)
            ax.plot([w.index[-1]], [w.values[-1]], "o", ms=2.8, color=STRAT_COLORS[name])
            ends.append((w.values[-1], name, w.index[-1]))
        placed = []
        for y, name, x in sorted(ends):
            yy = y if not placed else max(y, placed[-1] + 9_000)
            placed.append(yy)
            ax.annotate(f"{EN[name]}  {y/1000:,.0f}k", xy=(x, y),
                        xytext=(x + pd.Timedelta(days=45), yy), textcoords="data",
                        va="center", fontsize=7, color=INK, annotation_clip=False)
        ax.set_xlim(pd.Timestamp("2015-10-31"), pd.Timestamp("2026-02-28"))
        _years(ax)
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v/1000:,.0f}k"))
        _title(fig, "Maximum Sharpe took a lasting lead over 60/40 in March 2025",
               "Value of USD 100,000 invested at end-2015, after trading costs (USD, month-end values)")
        fig.savefig(path)
        plt.close(fig)


def weights(results: dict, names: list[str], path: Path):
    with plt.rc_context(RC):
        fig, axes = plt.subplots(len(names), 1, figsize=(6.7, 3.7), sharex=True)
        fig.subplots_adjust(left=0.075, right=0.985, top=0.80, bottom=0.07, hspace=0.5)
        for ax, name in zip(axes, names):
            reb = results[name].rebalances
            w = reb[[f"target_{a}" for a in ASSETS]].to_numpy().T
            x = list(reb.index) + [pd.Timestamp("2025-12-31")]
            w = np.concatenate([w, w[:, -1:]], axis=1)
            ax.stackplot(x, w, colors=[ASSET_COLORS[a] for a in ASSETS], step="post",
                         edgecolor="white", linewidth=0.6,
                         labels=[ASSET_EN[a] for a in ASSETS])
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
            ax.grid(False)
            ax.set_title(EN[name], fontsize=7.5, fontweight="bold", color=INK, loc="left", pad=3)
        _years(axes[-1])
        axes[0].legend(ncol=6, loc="lower left", bbox_to_anchor=(-0.01, 1.22), fontsize=6.4,
                       handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
        _title(fig, "Maximum Sharpe concentrated and switched; risk parity stayed diversified",
               "Target weights set at each of the 40 quarterly rebalancing dates (Dec 2015 – Sep 2025)")
        fig.savefig(path)
        plt.close(fig)


def est_vs_real(evr: pd.DataFrame, path: Path):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.3, 2.95))
        fig.subplots_adjust(left=0.17, right=0.96, top=0.84, bottom=0.14)
        lim = 0.15
        ax.axhline(0, color=AXIS, lw=0.6)
        ax.axvline(0, color=AXIS, lw=0.6)
        ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8)
        ax.text(0.105, 0.085, "perfect\nforecast", fontsize=6.3, color=INK2, ha="left", va="top")
        ax.scatter(evr["geschaetzt_quartal"], evr["realisiert_quartal"], s=16,
                   color=STRAT_COLORS["Maximum Sharpe"], edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_xlim(-0.10, lim); ax.set_ylim(-0.10, lim)
        ax.xaxis.set_major_locator(mtick.MultipleLocator(0.05))
        ax.yaxis.set_major_locator(mtick.MultipleLocator(0.05))
        ax.grid(True, axis="both")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Estimated quarterly return", fontsize=7)
        ax.set_ylabel("Realised quarterly return (before costs)", fontsize=7)
        _title(fig, "Forecasts were narrow, outcomes were not",
               "Maximum Sharpe portfolio, 40 quarters, 2016–2025")
        fig.savefig(path)
        plt.close(fig)


def frontier(fr: pd.DataFrame, points: dict, path: Path):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.3, 2.95))
        fig.subplots_adjust(left=0.15, right=0.96, top=0.84, bottom=0.14)
        ax.plot(fr["vol_ann"], fr["ret_ann"], color=INK2, lw=1.4, zorder=2)
        ax.text(fr["vol_ann"].iloc[-1], fr["ret_ann"].iloc[-1] + 0.004, "Efficient frontier\n(0–60% per ETF)",
                fontsize=6.3, color=INK2, ha="right", va="bottom")
        offs = {"60/40": (5, -7), "Gleichgewichtung": (-5, 6), "Minimum Variance": (5, -6),
                "Maximum Sharpe": (-5, 5), "Risk Parity": (5, -8)}
        for name, (v, r) in points.items():
            ax.plot(v, r, "o", ms=5, color=STRAT_COLORS[name], mec="white", mew=1, zorder=4)
            dx, dy = offs[name]
            ax.annotate(EN[name], xy=(v, r), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.6, color=INK, ha="right" if dx < 0 else "left")
        ax.grid(True, axis="both")
        ax.set_ylim(0.0, 0.165)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Estimated volatility (annualised)", fontsize=7)
        ax.set_ylabel("Estimated return (annualised)", fontsize=7)
        _title(fig, "The ex-ante view at the first rebalance",
               "Estimates from Dec 2012 – Nov 2015 returns")
        fig.savefig(path)
        plt.close(fig)


def drawdowns(results: dict, path: Path):
    """Drawdown paths of all five strategies, 2021-2023 (the 2022 episode)."""
    from src.metrics import drawdown
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.3, 3.25))
        fig.subplots_adjust(left=0.15, right=0.70, top=0.84, bottom=0.10)
        ends = []
        for name, r in results.items():
            dd = drawdown(r.monthly["wealth"]).loc["2021-10-31":"2023-12-31"]
            ax.plot(dd.index, dd.values, color=STRAT_COLORS[name], lw=1.0)
            i = dd.values.argmin()
            ends.append((dd.values[i], name, dd.index[i]))
        ax.set_xlim(pd.Timestamp("2021-10-31"), pd.Timestamp("2023-12-31"))
        placed = []
        for y, name, x in sorted(ends, reverse=True):
            yy = y if not placed else min(y, placed[-1] - 0.0115)
            placed.append(yy)
            ax.annotate(f"{EN[name]} {y:.1%}", xy=(pd.Timestamp("2023-12-31"), yy),
                        xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=6.4, color=INK, annotation_clip=False)
            ax.plot([pd.Timestamp("2023-12-31")], [yy], marker="s", ms=3,
                    color=STRAT_COLORS[name], clip_on=False)
        ax.set_ylim(-0.25, 0.01)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        _title(fig, "In 2022 bonds did not cushion equities",
               "Drawdown from previous peak, month-end; labels show the trough")
        fig.savefig(path)
        plt.close(fig)


def vol_decomposition(tab: pd.DataFrame, control_name: str, path: Path):
    """Volatility and Sharpe ratio: 60/40, the 60%-bond control and minimum variance."""
    names = ["60/40", control_name, "Minimum Variance"]
    labels = ["60/40", "60% AGG +\n8% each other ETF", "Minimum\nvariance"]
    colors = [STRAT_COLORS["60/40"], "#9c9c9c", STRAT_COLORS["Minimum Variance"]]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(3.3, 2.35), sharey=True)
        fig.subplots_adjust(left=0.30, right=0.97, top=0.70, bottom=0.08, wspace=0.12)
        y = np.arange(len(names))[::-1]
        for ax, col, title, fmt in [(axes[0], "Volatilitaet p.a.", "Volatility p.a.", lambda v: f"{v*100:.1f}%"),
                                    (axes[1], "Sharpe Ratio", "Sharpe ratio", lambda v: f"{v:.2f}")]:
            vals = [tab.loc[n, col] for n in names]
            ax.barh(y, vals, color=colors, height=0.58)
            for yy, v in zip(y, vals):
                ax.text(v, yy, " " + fmt(v), va="center", ha="left", fontsize=6.6, color=INK)
            ax.set_xlim(0, max(vals) * 1.45)
            ax.set_xticks([])
            ax.grid(False)
            ax.spines["bottom"].set_visible(False)
            ax.set_title(title, fontsize=7, color=INK2, loc="left", pad=2)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=6.6)
        _title(fig, "Most of the risk reduction is the bond weight",
               "Same 60% in AGG; the optimiser picks the other 40%", y=0.985)
        fig.savefig(path)
        plt.close(fig)


def sharpe_by_window(grid: pd.DataFrame, path: Path, cost_bp: int = 10):
    """Slope chart: Sharpe ratio of each strategy for 24, 36 and 60 months of history."""
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(3.3, 2.6))
        fig.subplots_adjust(left=0.13, right=0.62, top=0.76, bottom=0.12)
        wins = [24, 36, 60]
        ends = []
        for name in ["60/40", "Gleichgewichtung", "Minimum Variance", "Maximum Sharpe", "Risk Parity"]:
            v = [grid.loc[(w, cost_bp, name), "Sharpe Ratio"] for w in wins]
            ax.plot(range(3), v, color=STRAT_COLORS[name], lw=1.4, marker="o", ms=3.2)
            ends.append((v[-1], name))
        placed = []
        for yv, name in sorted(ends):
            yy = yv if not placed else max(yv, placed[-1] + 0.045)
            placed.append(yy)
            ax.annotate(f"{EN[name]} {yv:.2f}", xy=(2, yv), xytext=(2.12, yy), textcoords="data",
                        va="center", fontsize=6.4, color=INK, annotation_clip=False)
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{w} months" for w in wins])
        ax.set_xlim(-0.15, 2.1)
        ax.set_ylim(0.6, 1.2)
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
        _title(fig, "Maximum Sharpe's lead depends on the window",
               "Sharpe ratio by length of estimation history (10 bp costs)", y=0.985)
        fig.savefig(path)
        plt.close(fig)
