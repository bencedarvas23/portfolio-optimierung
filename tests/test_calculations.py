"""Automatische Kontrollen der Berechnungen (README, Abschnitt 6 'Wann ist das Projekt fertig?').

Ausfuehren mit:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import data
from src import metrics as mt
from src import strategies as st
from src.data import ASSETS


@pytest.fixture(scope="module")
def rets():
    _, r = data.get_data()
    return r


# 1. Beispielmonat aus dem README ------------------------------------------
def test_example_month_6040():
    positions = np.array([60_000.0, 40_000.0])          # SPY, AGG
    after = bt.drift(positions, np.array([-0.05, 0.01]))
    assert after.sum() == pytest.approx(97_400.0)
    assert after[0] / after.sum() == pytest.approx(0.5852, abs=1e-4)


# 2. Daten: 158 Monatsendkurse, 157 Renditen, keine Luecken ------------------
def test_data_quality(rets):
    mpx, _ = data.get_data()
    rep = data.check_returns(mpx, rets, "2012-11-30", "2025-12-31")
    assert rep["monatsendkurse"] == 158
    assert rep["monatsrenditen"] == 157
    assert rep["fehlende_monate"] == []
    assert rep["fehlende_renditen"] == 0
    assert rep["doppelte_daten"] == 0


# 3. Erste Umschichtung: Erstkauf kostet 100 USD -----------------------------
def test_first_purchase_cost(rets):
    res = bt.run_backtest(rets, st.fixed_6040)
    first = res.rebalances.iloc[0]
    assert first["cost_usd"] == pytest.approx(100.0)
    assert res.monthly["cost_usd"].iloc[0] == pytest.approx(100.0)


# 4. Alle Strategien: 120 gleiche Testmonate, 40 Umschichtungen, zulaessige Gewichte
def test_same_months_and_valid_weights(rets):
    results = bt.run_all(rets, st.STRATEGIES)
    idx = None
    for res in results.values():
        assert len(res.monthly) == 120
        assert len(res.rebalances) == 40
        assert res.monthly.index[0] == pd.Timestamp("2016-01-31")
        assert res.monthly.index[-1] == pd.Timestamp("2025-12-31")
        idx = res.monthly.index if idx is None else idx
        assert res.monthly.index.equals(idx)
        assert res.rebalances["solver_ok"].all()
        w = res.rebalances[[f"target_{a}" for a in ASSETS]].to_numpy()
        assert np.allclose(w.sum(axis=1), 1)
        assert (w >= -1e-9).all() and (w <= 0.60 + 1e-9).all()


# 5. Zeitliche Trennung: Fenster endet einen Monat vor dem Handel -------------
def test_estimation_window_timing(rets):
    res = bt.run_backtest(rets, st.min_variance)
    first = res.rebalances.iloc[0]
    assert first["window_start"] == pd.Timestamp("2012-12-31")
    assert first["window_end"] == pd.Timestamp("2015-11-30")
    last = res.rebalances.iloc[-1]
    assert res.rebalances.index[-1] == pd.Timestamp("2025-09-30")
    assert last["window_start"] == pd.Timestamp("2022-09-30")
    assert last["window_end"] == pd.Timestamp("2025-08-31")


# 6. Kein Blick in die Zukunft: Kurse ab 2020 aendern -> Ergebnisse bis 2019 gleich
@pytest.mark.parametrize("name", list(st.STRATEGIES))
def test_no_look_ahead(rets, name):
    fn = st.STRATEGIES[name]
    base = bt.run_backtest(rets, fn)
    rng = np.random.default_rng(0)
    fake = rets.copy()
    mask = fake.index >= "2020-01-01"
    fake.loc[mask, data.TICKERS] = rng.normal(0, 0.05, size=(mask.sum(), len(data.TICKERS)))
    alt = bt.run_backtest(fake, fn)
    a = base.monthly.loc[:"2019-12-31"]
    b = alt.monthly.loc[:"2019-12-31"]
    pd.testing.assert_frame_equal(a, b)
    # und ab 2020 unterscheiden sie sich tatsaechlich
    assert not np.allclose(base.monthly.loc["2020-01-31":, "wealth"],
                           alt.monthly.loc["2020-01-31":, "wealth"])


# 7. Handelskosten ---------------------------------------------------------
def test_no_cost_without_trade():
    w = np.array([0.6, 0.4])
    cost, traded = bt.trading_cost(100_000, w, w, 0.001)
    assert cost == 0 and traded == 0


def test_cost_example_from_readme():
    # 5'000 verkaufen und 5'000 kaufen bei 100'000 Vermoegen -> 10 USD
    cost, traded = bt.trading_cost(100_000, np.array([0.60, 0.40]),
                                   np.array([0.55, 0.45]), 0.001)
    assert traded == pytest.approx(10_000)
    assert cost == pytest.approx(10.0)


def test_higher_costs_reduce_wealth(rets):
    finals = [bt.run_backtest(rets, st.equal_weight, cost_rate=c).monthly["wealth"].iloc[-1]
              for c in (0.0, 0.001, 0.0025)]
    assert finals[0] > finals[1] > finals[2]


# 8. Risk Parity: gleiche Risikobeitraege, wenn die 60%-Grenze nicht greift ---
def test_risk_parity_equal_contributions(rets):
    res = bt.run_backtest(rets, st.risk_parity)
    for date, est in res.estimates.items():
        w = res.rebalances.loc[date, [f"target_{a}" for a in ASSETS]].to_numpy(float)
        rc = st.risk_contributions(w, est.cov)
        assert rc.sum() == pytest.approx(1.0)
        if w.max() < 0.60 - 1e-4:
            assert np.allclose(rc, 1 / 6, atol=1e-3)


# 9. Optimierer finden wirklich das Optimum (Stichprobe gegen Zufallsportfolios)
def test_optimizers_beat_random_portfolios(rets):
    win = bt.estimation_window(rets, pd.Timestamp("2015-12-31"), 36)
    est = st.estimate(win, win[data.RISK_FREE])
    w_mv = st.min_variance(est).weights
    w_ms = st.max_sharpe(est).weights
    rng = np.random.default_rng(1)
    for _ in range(2000):
        w = rng.dirichlet(np.ones(len(ASSETS)))
        if w.max() > 0.60:
            continue
        assert st.port_variance(w_mv, est.cov) <= st.port_variance(w, est.cov) + 1e-12
        assert st.sharpe(w_ms, est.mu, est.cov, est.rf) >= st.sharpe(w, est.mu, est.cov, est.rf) - 1e-9


# 10. Drawdown inklusive Startkapital -----------------------------------------
def test_drawdown_includes_start_capital():
    w = pd.Series([95_000.0, 99_000.0, 90_000.0],
                  index=pd.date_range("2016-01-31", periods=3, freq="ME"))
    dd = mt.drawdown(w, 100_000)
    assert dd.iloc[0] == pytest.approx(-0.05)
    assert dd.min() == pytest.approx(-0.10)


# 11. Kontrollportfolio: 60 % AGG, Rest je 8 % --------------------------------
def test_control_portfolio_weights():
    w = st.bonds60_rest_equal().weights
    st.check_weights(w)
    assert w[ASSETS.index("AGG")] == pytest.approx(0.60)
    assert np.allclose(np.delete(w, ASSETS.index("AGG")), 0.08)
