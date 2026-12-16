"""Schritt 2 und 4: Der historische Test (Backtest).

Ablauf fuer jede Strategie:
  1. Ende Dezember 2015 liegen 100'000 USD in bar vor.
  2. An jedem Quartalsende (Dez. 2015 bis Sept. 2025) werden die Zielgewichte
     berechnet. Dafuer werden nur Monatsrenditen verwendet, die mindestens
     einen Monat VOR dem Handelstermin enden (ein Monat Abstand).
  3. Handelskosten = Vermoegen x Kostensatz x Summe der absoluten
     Gewichtsaenderungen. Sie werden vom Vermoegen abgezogen.
  4. Zwischen den Umschichtungen "driften" die Positionen mit den Kursen.
     Es wird nicht jeden Monat zurueck auf die Zielgewichte gesetzt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import ASSETS, RISK_FREE
from .strategies import Estimates, check_weights, estimate

INITIAL_CAPITAL = 100_000.0
FIRST_DECISION = pd.Timestamp("2015-12-31")
LAST_MONTH = pd.Timestamp("2025-12-31")


def drift(positions: np.ndarray, month_returns: np.ndarray) -> np.ndarray:
    """Positionen nach einem Monat: jeder Betrag waechst mit seiner Rendite."""
    return positions * (1 + month_returns)


def trading_cost(wealth: float, w_current: np.ndarray, w_target: np.ndarray,
                 cost_rate: float) -> tuple[float, float]:
    """Kosten und gehandeltes Volumen (USD) einer Umschichtung."""
    traded = wealth * np.abs(w_target - w_current).sum()
    return cost_rate * traded, traded


def decision_dates(first=FIRST_DECISION, last_month=LAST_MONTH) -> list[pd.Timestamp]:
    """Quartalsenden von Dez. 2015 bis zum letzten Quartal vor Testende."""
    dates = pd.date_range(first, last_month, freq="QE")
    return [d for d in dates if d < last_month]


def estimation_window(rets: pd.DataFrame, decision: pd.Timestamp,
                      window: int, gap: int = 1) -> pd.DataFrame:
    """Die `window` Monatsrenditen, die `gap` Monate vor dem Handel enden."""
    last = (decision - pd.offsets.MonthEnd(gap))
    win = rets.loc[:last].iloc[-window:]
    if len(win) != window:
        raise ValueError(f"Zu wenig Historie fuer Entscheidung {decision:%Y-%m}")
    # Schutz gegen Look-Ahead-Bias: kein Monat im Fenster darf >= Handelsmonat sein
    assert win.index.max() < decision
    return win


@dataclass
class BacktestResult:
    name: str
    monthly: pd.DataFrame       # je Monat: Vermoegen, Nettorendite, Kosten, Gewichte
    rebalances: pd.DataFrame    # je Umschichtung: Ziel- und Ist-Gewichte, Kosten
    estimates: dict             # Entscheidung -> Estimates


def run_backtest(rets: pd.DataFrame, strategy, name: str = "", window: int = 36,
                 cost_rate: float = 0.001, gap: int = 1,
                 cov_method: str = "sample",
                 initial: float = INITIAL_CAPITAL,
                 first_decision: pd.Timestamp = FIRST_DECISION,
                 last_month: pd.Timestamp = LAST_MONTH) -> BacktestResult:
    decisions = decision_dates(first_decision, last_month)
    test_months = rets.loc[first_decision + pd.offsets.MonthEnd(1):last_month].index

    positions = np.zeros(len(ASSETS))   # USD je ETF, am Anfang alles in bar
    cash = initial
    monthly_rows, rebal_rows, est_store = [], [], {}

    def rebalance(date: pd.Timestamp):
        nonlocal positions, cash
        wealth = positions.sum() + cash
        w_current = positions / wealth
        win = estimation_window(rets, date, window, gap)
        est: Estimates = estimate(win, win[RISK_FREE], cov_method)
        res = strategy(est)
        w_target = res.weights
        check_weights(w_target)
        cost, traded = trading_cost(wealth, w_current, w_target, cost_rate)
        wealth_after = wealth - cost
        positions = wealth_after * w_target
        cash = 0.0
        est_store[date] = est
        rebal_rows.append({
            "date": date,
            "window_start": est.start, "window_end": est.end,
            "wealth_before": wealth, "traded_usd": traded, "cost_usd": cost,
            "solver_ok": res.success,
            "n_at_cap": int((w_target > 0.60 - 1e-4).sum()),
            **{f"target_{a}": w for a, w in zip(ASSETS, w_target)},
            **{f"before_{a}": w for a, w in zip(ASSETS, w_current)},
            **{f"extra_{k}": v for k, v in res.extra.items()
               if np.isscalar(v)},
            "est_port_return_m": float(w_target @ est.mu),
        })
        return cost, traded

    # Erste Entscheidung Ende Dezember 2015 (vor dem ersten Testmonat)
    pending_cost, pending_traded = rebalance(first_decision)
    prev_wealth = initial

    for month in test_months:
        positions = drift(positions, rets.loc[month, ASSETS].to_numpy())
        cost, traded = 0.0, 0.0
        if month in decisions and month != first_decision:
            cost, traded = rebalance(month)
        wealth = positions.sum() + cash
        weights = positions / wealth
        # Die Erstkaufkosten vom Dez. 2015 gehen in die Januar-Rendite ein
        cost += pending_cost; traded += pending_traded
        pending_cost = pending_traded = 0.0
        net_ret = wealth / prev_wealth - 1
        monthly_rows.append({
            "month": month, "wealth": wealth, "net_return": net_ret,
            "rf": rets.loc[month, RISK_FREE], "cost_usd": cost, "traded_usd": traded,
            "rebalanced": month in decisions,
            **{f"w_{a}": w for a, w in zip(ASSETS, weights)},
        })
        prev_wealth = wealth

    monthly = pd.DataFrame(monthly_rows).set_index("month")
    rebal = pd.DataFrame(rebal_rows).set_index("date")
    return BacktestResult(name, monthly, rebal, est_store)


def run_all(rets: pd.DataFrame, strategies: dict, **kwargs) -> dict[str, BacktestResult]:
    return {name: run_backtest(rets, fn, name=name, **kwargs)
            for name, fn in strategies.items()}
