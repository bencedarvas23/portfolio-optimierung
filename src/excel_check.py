"""Excel-Datei zum Nachrechnen der ersten drei Monate der 60/40-Strategie.

Alle Rechenschritte stehen als Excel-Formeln in der Datei. Die letzte Spalte
zeigt das Ergebnis aus Python. Stimmen beide ueberein, rechnet der Backtest
nachweislich so, wie im README beschrieben.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

INPUT_FILL = PatternFill("solid", fgColor="FFF4CC")
MONTHS_DE = ["Jan.", "Feb.", "März", "Apr.", "Mai", "Juni", "Juli", "Aug.", "Sept.", "Okt.", "Nov.", "Dez."]


def write_6040_check(monthly_prices: pd.DataFrame, res_6040, path: Path,
                     cost_rate: float = 0.001):
    months = [pd.Timestamp(d) for d in ("2015-12-31", "2016-01-31", "2016-02-29", "2016-03-31")]
    px = monthly_prices.loc[months, ["SPY", "AGG"]]
    py_wealth = res_6040.monthly["wealth"]

    wb = Workbook()
    ws = wb.active
    ws.title = "60-40 Nachrechnung"
    ws["A1"] = "60/40-Backtest: erste drei Monate zum Nachrechnen"
    ws["A1"].font = Font(bold=True, size=13)
    ws["A2"] = ("Gelbe Zellen sind Eingaben (bereinigte Monatsendkurse von Yahoo Finance). "
                "Alle anderen Zellen sind Formeln. Spalte N zeigt das Python-Ergebnis.")
    ws["A4"], ws["B4"] = "Startkapital USD", 100000
    ws["A5"], ws["B5"] = "Kostensatz je gehandeltem Dollar", cost_rate
    ws["A6"], ws["B6"] = "Zielgewicht SPY", 0.6
    ws["A7"], ws["B7"] = "Zielgewicht AGG", 0.4
    for c in ("B4", "B5", "B6", "B7"):
        ws[c].fill = INPUT_FILL

    head = ["Monat", "Kurs SPY", "Kurs AGG", "Rendite SPY", "Rendite AGG",
            "SPY vor Handel", "AGG vor Handel", "Vermoegen vor Handel",
            "Gewicht SPY vor Handel", "Kosten", "SPY nach Handel", "AGG nach Handel",
            "Vermoegen nach Handel", "Python: Vermoegen", "Differenz"]
    r0 = 9
    for j, h in enumerate(head, start=1):
        cell = ws.cell(row=r0, column=j, value=h)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    for i, m in enumerate(months):
        r = r0 + 1 + i
        ws.cell(row=r, column=1, value=f"{MONTHS_DE[m.month - 1]} {m.year}")
        ws.cell(row=r, column=2, value=float(px.loc[m, "SPY"])).fill = INPUT_FILL
        ws.cell(row=r, column=3, value=float(px.loc[m, "AGG"])).fill = INPUT_FILL
        if i == 0:
            # Dezember 2015: Erstkauf aus Bargeld
            ws.cell(row=r, column=6, value=0)
            ws.cell(row=r, column=7, value=0)
            ws.cell(row=r, column=8, value="=$B$4")
            ws.cell(row=r, column=9, value=0)
            ws.cell(row=r, column=10, value=f"=H{r}*$B$5*(ABS($B$6-0)+ABS($B$7-0))")
            rebalance = True
        else:
            ws.cell(row=r, column=4, value=f"=B{r}/B{r-1}-1")
            ws.cell(row=r, column=5, value=f"=C{r}/C{r-1}-1")
            ws.cell(row=r, column=6, value=f"=K{r-1}*(1+D{r})")
            ws.cell(row=r, column=7, value=f"=L{r-1}*(1+E{r})")
            ws.cell(row=r, column=8, value=f"=F{r}+G{r}")
            ws.cell(row=r, column=9, value=f"=F{r}/H{r}")
            rebalance = m.month == 3
            if rebalance:
                ws.cell(row=r, column=10,
                        value=f"=H{r}*$B$5*(ABS($B$6-I{r})+ABS($B$7-(1-I{r})))")
            else:
                ws.cell(row=r, column=10, value=0)
        if rebalance:
            ws.cell(row=r, column=11, value=f"=(H{r}-J{r})*$B$6")
            ws.cell(row=r, column=12, value=f"=(H{r}-J{r})*$B$7")
        else:
            ws.cell(row=r, column=11, value=f"=F{r}")
            ws.cell(row=r, column=12, value=f"=G{r}")
        ws.cell(row=r, column=13, value=f"=K{r}+L{r}")
        if i > 0:
            ws.cell(row=r, column=14, value=float(py_wealth.loc[m]))
            ws.cell(row=r, column=15, value=f"=M{r}-N{r}")

    for col, fmt in zip("BCDEFGHIJKLMNO",
                        ["0.0000", "0.0000", "0.00%", "0.00%", "#,##0.00", "#,##0.00",
                         "#,##0.00", "0.00%", "#,##0.00", "#,##0.00", "#,##0.00",
                         "#,##0.00", "#,##0.00", "0.000000"]):
        for r in range(r0 + 1, r0 + 5):
            ws[f"{col}{r}"].number_format = fmt
    ws["B5"].number_format = "0.00%"
    ws["B6"].number_format = ws["B7"].number_format = "0%"
    ws.column_dimensions["A"].width = 34
    for col in "BCDEFGHIJKLMNO":
        ws.column_dimensions[col].width = 14
    ws.row_dimensions[r0].height = 45

    n = r0 + 7
    notes = [
        "So liest du die Tabelle:",
        "Dez. 2015: 100'000 USD werden zu 60 % in SPY und 40 % in AGG investiert. "
        "Der Erstkauf kostet 0,1 % von 100'000 = 100 USD.",
        "Jan. und Feb. 2016: Die Positionen wachsen mit ihrer Monatsrendite. Es wird nicht umgeschichtet, "
        "darum weicht das SPY-Gewicht von 60 % ab.",
        "Maerz 2016: Quartalsende. Die Gewichte werden auf 60/40 zurueckgesetzt. "
        "Die Kosten sind 0,1 % des gehandelten Betrags.",
        "Die Differenz in Spalte O muss praktisch 0 sein.",
    ]
    for k, t in enumerate(notes):
        ws.cell(row=n + k, column=1, value=t).font = Font(bold=(k == 0))
    wb.save(path)
