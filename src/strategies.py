"""Schritt 2 und 3: Die fuenf Strategien.

Jede Strategie ist eine Funktion, die aus den Daten eines Schaetzfensters
die Zielgewichte der sechs ETFs berechnet. Der Backtest ruft diese Funktion
an jedem Umschichtungstermin auf und kennt sonst keinen Unterschied zwischen
den Strategien.

Regeln fuer alle Optimierungen (README, Schritt 3):
  * Gewichte summieren sich zu 100 %
  * kein ETF ueber 60 %
  * keine Leerverkaeufe (Gewicht >= 0) und keine Kreditfinanzierung
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .data import ASSETS

MAX_WEIGHT = 0.60
TOL = 1e-6
N = len(ASSETS)


# --------------------------------------------------------------------------
# Schaetzung von mu, Kovarianz und risikofreiem Zins
# --------------------------------------------------------------------------
@dataclass
class Estimates:
    mu: np.ndarray        # mittlere Monatsrendite je ETF
    cov: np.ndarray       # Kovarianzmatrix der Monatsrenditen
    rf: float             # mittlere BIL-Monatsrendite im Fenster
    n_obs: int            # Anzahl Monate im Fenster
    start: pd.Timestamp   # erster Monat im Fenster
    end: pd.Timestamp     # letzter Monat im Fenster


def estimate(window: pd.DataFrame, rf_window: pd.Series,
             cov_method: str = "sample") -> Estimates:
    """Schaetzt mu, Kovarianz und rf aus einem Fenster von Monatsrenditen."""
    x = window[ASSETS].to_numpy()
    if np.isnan(x).any() or rf_window.isna().any():
        raise ValueError("Fehlende Renditen im Schaetzfenster")
    mu = x.mean(axis=0)
    if cov_method == "sample":
        cov = np.cov(x, rowvar=False, ddof=1)
    elif cov_method == "ledoit_wolf":
        # Ledoit-Wolf zieht die Stichproben-Kovarianz Richtung einer
        # einfacheren Zielmatrix und daempft so zufaellige Ausreisser.
        # Auf ddof=1 skaliert, damit sie mit der Stichproben-Kovarianz vergleichbar ist.
        n = x.shape[0]
        cov = LedoitWolf().fit(x).covariance_ * n / (n - 1)
    else:
        raise ValueError(cov_method)
    return Estimates(mu, cov, float(rf_window.mean()), len(window),
                     window.index[0], window.index[-1])


# --------------------------------------------------------------------------
# Kennzahlen eines Portfolios aus Sicht der Schaetzung (README-Tabelle)
# --------------------------------------------------------------------------
def port_return(w, mu):
    return w @ mu


def port_variance(w, cov):
    return w @ cov @ w


def port_vol(w, cov):
    return np.sqrt(w @ cov @ w)


def sharpe(w, mu, cov, rf):
    return (w @ mu - rf) / np.sqrt(w @ cov @ w)


def risk_contributions(w, cov):
    """Anteil jedes ETF am Gesamtrisiko. Die Anteile summieren sich zu 1."""
    return w * (cov @ w) / (w @ cov @ w)


# --------------------------------------------------------------------------
# Hilfsfunktionen fuer den Optimierer
# --------------------------------------------------------------------------
BOUNDS = [(0.0, MAX_WEIGHT)] * N
SUM_TO_ONE = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
EQUAL = np.full(N, 1.0 / N)


@dataclass
class OptResult:
    weights: np.ndarray
    success: bool
    message: str
    extra: dict = field(default_factory=dict)


def check_weights(w: np.ndarray) -> None:
    """Bricht ab, wenn Gewichte die Regeln verletzen."""
    if abs(w.sum() - 1) > 1e-6:
        raise ValueError(f"Gewichte summieren sich zu {w.sum():.6f}")
    if (w < -TOL).any() or (w > MAX_WEIGHT + TOL).any():
        raise ValueError(f"Gewichtsgrenzen verletzt: {np.round(w, 4)}")


def _clean(w: np.ndarray) -> np.ndarray:
    """Entfernt winzige Rundungsfehler des Solvers (z. B. -1e-12)."""
    w = np.clip(w, 0.0, MAX_WEIGHT)
    return w / w.sum()


def _solve(objective, x0, constraints=(SUM_TO_ONE,)) -> OptResult:
    res = minimize(objective, x0, method="SLSQP", bounds=BOUNDS,
                   constraints=list(constraints),
                   options={"ftol": 1e-12, "maxiter": 1000})
    w = _clean(res.x)
    ok = bool(res.success) and abs(res.x.sum() - 1) < 1e-6 \
        and (res.x > -TOL).all() and (res.x < MAX_WEIGHT + TOL).all()
    return OptResult(w, ok, res.message)


# --------------------------------------------------------------------------
# Die fuenf Strategien
# --------------------------------------------------------------------------
def fixed_6040(est: Estimates | None = None) -> OptResult:
    w = np.zeros(N)
    w[ASSETS.index("SPY")] = 0.60
    w[ASSETS.index("AGG")] = 0.40
    return OptResult(w, True, "fest")


def equal_weight(est: Estimates | None = None) -> OptResult:
    return OptResult(EQUAL.copy(), True, "fest")


def min_variance(est: Estimates) -> OptResult:
    # Kovarianz wird mit 10'000 skaliert (Prozent statt Dezimal), damit der
    # Solver mit gut lesbaren Zahlen rechnet. Das aendert die Loesung nicht.
    cov = est.cov * 1e4
    return _solve(lambda w: port_variance(w, cov), EQUAL)


def max_sharpe(est: Estimates, n_random_starts: int = 20, seed: int = 42) -> OptResult:
    """Hoechste geschaetzte Sharpe Ratio. Mehrere Startgewichte, bestes Ergebnis zaehlt."""
    rng = np.random.default_rng(seed)
    starts = [EQUAL]
    while len(starts) < 1 + n_random_starts:
        s = rng.dirichlet(np.ones(N))
        if s.max() <= MAX_WEIGHT:          # nur zulaessige Startgewichte
            starts.append(s)
    results = []
    for x0 in starts:
        r = _solve(lambda w: -sharpe(w, est.mu, est.cov, est.rf), x0)
        if r.success:
            results.append((sharpe(r.weights, est.mu, est.cov, est.rf), r))
    if not results:
        raise RuntimeError("Maximum Sharpe: kein Startwert erfolgreich")
    best_sr, best = max(results, key=lambda t: t[0])
    srs = np.array([t[0] for t in results])
    best.extra = {
        "starts_ok": len(results),
        "starts_total": len(starts),
        # Wie stark unterscheiden sich die Loesungen der Startwerte?
        "sr_spread": float(srs.max() - srs.min()),
        "max_weight_diff": float(max(np.abs(r.weights - best.weights).max() for _, r in results)),
    }
    return best


def risk_parity(est: Estimates) -> OptResult:
    """Gleiche Risikobeitraege: jeder ETF soll 1/6 des Risikos tragen."""
    cov = est.cov * 1e4
    target = 1.0 / N

    def objective(w):
        return 1e4 * np.sum((risk_contributions(w, cov) - target) ** 2)

    # Startwert: Gewichte umgekehrt proportional zur Volatilitaet
    inv_vol = 1 / np.sqrt(np.diag(cov))
    x0 = np.minimum(inv_vol / inv_vol.sum(), MAX_WEIGHT)
    x0 = x0 / x0.sum()
    r = _solve(objective, x0)
    r.extra = {"risk_contributions": risk_contributions(r.weights, cov)}
    return r


def bonds60_rest_equal(est: Estimates | None = None) -> OptResult:
    """Kontrollportfolio: 60 % AGG wie Minimum Variance, Rest gleichmaessig (je 8 %).

    Zeigt, wie viel der Risikosenkung von Minimum Variance allein vom
    Anleihenanteil kommt und wie viel die Optimierung zusaetzlich bringt.
    """
    w = np.full(N, 0.40 / (N - 1))
    w[ASSETS.index("AGG")] = 0.60
    return OptResult(w, True, "fest")


CONTROL_NAME = "60 % AGG, Rest gleichgewichtet"

STRATEGIES = {
    "60/40": fixed_6040,
    "Gleichgewichtung": equal_weight,
    "Minimum Variance": min_variance,
    "Maximum Sharpe": max_sharpe,
    "Risk Parity": risk_parity,
}
OPTIMIZED = ["Minimum Variance", "Maximum Sharpe", "Risk Parity"]


# --------------------------------------------------------------------------
# Efficient Frontier (Schritt 6, Grafik 4)
# --------------------------------------------------------------------------
def efficient_frontier(est: Estimates, n_points: int = 40) -> pd.DataFrame:
    """Minimale Varianz fuer Zielrenditen von Minimum Variance bis zur hoechsten
    unter den Gewichtsgrenzen erreichbaren Rendite. Ergebnis annualisiert."""
    w_mv = min_variance(est).weights
    r_min = port_return(w_mv, est.mu)
    # hoechste erreichbare Rendite: 60 % im besten, 40 % im zweitbesten ETF
    top = np.sort(est.mu)[::-1]
    r_max = MAX_WEIGHT * top[0] + (1 - MAX_WEIGHT) * top[1]
    cov = est.cov * 1e4
    rows = []
    for target in np.linspace(r_min, r_max, n_points):
        cons = (SUM_TO_ONE, {"type": "eq", "fun": lambda w, t=target: (w @ est.mu - t) * 1e2})
        r = _solve(lambda w: port_variance(w, cov), w_mv, cons)
        if r.success:
            w = r.weights
            rows.append({"vol_ann": port_vol(w, est.cov) * np.sqrt(12),
                         "ret_ann": port_return(w, est.mu) * 12})
    return pd.DataFrame(rows)
