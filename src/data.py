"""Schritt 1: Kursdaten laden, pruefen und in Monatsrenditen umrechnen.

Quelle: Yahoo Finance (Chart-API), um Ausschuettungen und Splits bereinigte
Schlusskurse ("adjclose") in USD. Die geladenen Tageskurse werden mit Quelle,
Abrufdatum und Einstellungen lokal gespeichert. Alle weiteren Berechnungen
lesen nur noch diese gespeicherte Datei, damit die Ergebnisse reproduzierbar
bleiben, auch wenn Yahoo seine Daten spaeter anpasst.
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = ["SPY", "EFA", "EEM", "AGG", "GLD", "VNQ"]  # die sechs investierbaren ETFs
RISK_FREE = "BIL"                                      # kurzlaufende US-Schatzwechsel
TICKERS = ASSETS + [RISK_FREE]

# Tageskurse ab Oktober 2010 (fuer das 60-Monats-Fenster ab Nov. 2010) bis Ende 2025
DOWNLOAD_START = "2010-10-01"
DOWNLOAD_END = "2026-01-01"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DAILY_FILE = RAW_DIR / "prices_daily_adjclose.csv"
META_FILE = RAW_DIR / "metadata.json"

YAHOO_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
)


# --------------------------------------------------------------------------
# Download (wird nur einmal ausgefuehrt, danach wird die CSV-Datei verwendet)
# --------------------------------------------------------------------------
def _download_one(ticker: str, start: str, end: str) -> pd.Series:
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(pd.Timestamp(end, tz="UTC").timestamp())
    req = urllib.request.Request(
        YAHOO_URL.format(ticker=ticker, p1=p1, p2=p2),
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    result = payload["chart"]["result"][0]
    if result["meta"].get("currency") != "USD":
        raise ValueError(f"{ticker}: Waehrung ist nicht USD")
    # Yahoo liefert Unix-Zeitstempel; in New Yorker Handelsdatum umrechnen
    dates = (
        pd.to_datetime(result["timestamp"], unit="s", utc=True)
        .tz_convert("America/New_York")
        .normalize()
        .tz_localize(None)
    )
    adj = result["indicators"]["adjclose"][0]["adjclose"]
    close = result["indicators"]["quote"][0]["close"]
    adj_s = pd.Series(adj, index=dates, name=ticker, dtype="float64")
    close_s = pd.Series(close, index=dates, name=ticker, dtype="float64")
    divs = result.get("events", {}).get("dividends", {})
    div_s = pd.Series(
        {pd.Timestamp(v["date"], unit="s", tz="UTC").tz_convert("America/New_York")
           .normalize().tz_localize(None): v["amount"] for v in divs.values()},
        name=ticker, dtype="float64",
    ).sort_index()
    return adj_s, close_s, div_s


def download_prices(start: str = DOWNLOAD_START, end: str = DOWNLOAD_END) -> pd.DataFrame:
    """Laedt die bereinigten Tageskurse aller sieben Kuerzel und speichert sie."""
    adj, close, divs = [], [], []
    for t in TICKERS:
        a, c, d = _download_one(t, start, end)
        adj.append(a); close.append(c); divs.append(d)
        time.sleep(0.5)
    daily = pd.concat(adj, axis=1)
    daily.index.name = "date"

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_FILE, float_format="%.6f")
    # Unbereinigte Kurse und Ausschuettungen nur fuer die Handrechnung (Kontrolle)
    raw_close = pd.concat(close, axis=1); raw_close.index.name = "date"
    raw_close.to_csv(RAW_DIR / "prices_daily_close_unadjusted.csv", float_format="%.4f")
    div_long = pd.concat(divs, axis=1).sort_index(); div_long.index.name = "ex_date"
    div_long.to_csv(RAW_DIR / "dividends.csv", float_format="%.6f")
    meta = {
        "quelle": "Yahoo Finance Chart-API (query1.finance.yahoo.com/v8/finance/chart)",
        "feld": "adjclose (um Ausschuettungen und Splits bereinigter Schlusskurs, USD); zusaetzlich unbereinigte Schlusskurse und Ausschuettungen fuer die Handrechnung",
        "intervall": "1d",
        "zeitraum_angefragt": [start, end],
        "abgerufen_am_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kuerzel": TICKERS,
        "hinweis": "Bereinigte Kurse werden von Yahoo rueckwirkend skaliert. "
                   "Das Niveau kann sich bei spaeterem Abruf aendern, die Renditen kaum.",
    }
    META_FILE.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return daily


def load_daily_prices() -> pd.DataFrame:
    """Liest die gespeicherten Tageskurse (keine Internetverbindung noetig)."""
    if not DAILY_FILE.exists():
        raise FileNotFoundError(
            f"{DAILY_FILE} fehlt. Zuerst 'python run_analysis.py --download' ausfuehren."
        )
    daily = pd.read_csv(DAILY_FILE, index_col="date", parse_dates=True)
    return daily[TICKERS]


# --------------------------------------------------------------------------
# Monatsendkurse und Renditen
# --------------------------------------------------------------------------
def to_month_end_prices(daily: pd.DataFrame) -> pd.DataFrame:
    """Kurs am letzten gemeinsamen Handelstag jedes Monats.

    Tage, an denen mindestens ein Kuerzel keinen Kurs hat, werden verworfen.
    Danach wird je Monat der letzte verbleibende Tag genommen. Der Index ist
    das Monatsende (z. B. 2015-12-31), die Spalte 'trading_day' zeigt den
    tatsaechlich verwendeten Handelstag.
    """
    common = daily.dropna(how="any")
    period = common.index.to_period("M")
    last_day = common.groupby(period).tail(1)
    monthly = last_day.copy()
    monthly["trading_day"] = last_day.index
    monthly.index = last_day.index.to_period("M").to_timestamp("M")
    monthly.index.name = "month"
    return monthly


def monthly_returns(monthly_prices: pd.DataFrame) -> pd.DataFrame:
    """Rendite = Kurs Monatsende / Kurs vorheriges Monatsende - 1.

    Es wird bewusst kein fillna verwendet: eine fehlende Beobachtung bleibt NaN
    und wird von check_returns gemeldet, statt als 0 % Rendite einzugehen.
    """
    prices = monthly_prices[TICKERS]
    rets = prices / prices.shift(1) - 1
    return rets.iloc[1:]


def check_returns(monthly_prices: pd.DataFrame, rets: pd.DataFrame,
                  start: str, end: str, extreme: float = 0.20) -> dict:
    """Qualitaetskontrollen fuer einen Zeitraum von Monatsendkursen."""
    px = monthly_prices.loc[start:end]
    expected = pd.date_range(start, end, freq="ME")
    r = rets.loc[px.index[1]:end] if len(px) > 1 else rets.iloc[0:0]
    report = {
        "zeitraum": f"{start[:7]} bis {end[:7]}",
        "monatsendkurse": int(len(px)),
        "erwartete_monate": int(len(expected)),
        "fehlende_monate": [d.strftime("%Y-%m") for d in expected.difference(px.index)],
        "doppelte_daten": int(px.index.duplicated().sum()),
        "fehlende_kurse": int(px[TICKERS].isna().sum().sum()),
        "monatsrenditen": int(len(r)),
        "fehlende_renditen": int(r.isna().sum().sum()),
        "extreme_renditen": [
            f"{d.strftime('%Y-%m')} {t}: {v:+.1%}"
            for (d, t), v in r.stack().items() if abs(v) > extreme
        ],
    }
    return report


def get_data(download: bool = False):
    """Hauptfunktion fuer die anderen Module: Monatskurse und Monatsrenditen."""
    daily = download_prices() if download else load_daily_prices()
    mpx = to_month_end_prices(daily)
    rets = monthly_returns(mpx)
    return mpx, rets
