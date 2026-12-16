"""Schritt 5: Kennzahlen und Vergleich der Strategien."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import INITIAL_CAPITAL, BacktestResult


def drawdown(wealth: pd.Series, initial: float = INITIAL_CAPITAL) -> pd.Series:
    """Verlust seit dem letzten Hoechststand, inklusive Startkapital."""
    w = pd.concat([pd.Series([initial], index=[wealth.index[0] - pd.offsets.MonthEnd(1)]), wealth])
    dd = w / w.cummax() - 1
    return dd.iloc[1:]


def summarize(res: BacktestResult, initial: float = INITIAL_CAPITAL) -> dict:
    m = res.monthly
    n = len(m)
    excess = m["net_return"] - m["rf"]
    final = m["wealth"].iloc[-1]
    return {
        "Strategie": res.name,
        "Endvermoegen USD": final,
        "CAGR": (final / initial) ** (12 / n) - 1,
        "Volatilitaet p.a.": m["net_return"].std(ddof=1) * np.sqrt(12),
        "Sharpe Ratio": np.sqrt(12) * excess.mean() / excess.std(ddof=1),
        "Max Drawdown": drawdown(m["wealth"], initial).min(),
        "Handelsvolumen USD": m["traded_usd"].sum(),
        "Kosten USD": m["cost_usd"].sum(),
        "Testmonate": n,
    }


def comparison_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    return pd.DataFrame([summarize(r) for r in results.values()]).set_index("Strategie")
