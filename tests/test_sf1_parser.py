"""Tests for Option A US Domestic SF1 XBRL parser: causality, Q4 derivation, and Sharadar signs."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from antenna.transforms.sf1 import SF1_COLUMNS, parse_companyfacts_to_sf1


def _make_synthetic_companyfacts() -> dict:
    """Four consecutive quarters (Q1..Q3 standalone + 9M + FY) plus a later Q1 restatement."""
    def _flow(entries):
        return {"units": {"USD": entries}}

    # Q1 2025: Jan-Mar (initially filed 2025-05-01 rev=100; restated in 2026-05-01 10-Q to rev=110!)
    # Q2 2025: Apr-Jun (filed 2025-08-01 rev=120)
    # Q3 2025: Jul-Sep (filed 2025-11-01 rev=130, 9M=350)
    # FY 2025: Jan-Dec (filed 2026-02-20 rev=500 -> Q4 must be derived as 500 - 350 = 150!)
    rev_entries = [
        {"start": "2025-01-01", "end": "2025-03-31", "val": 100.0, "filed": "2025-05-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-03-31", "val": 110.0, "filed": "2026-05-01", "form": "10-Q"},
        {"start": "2025-04-01", "end": "2025-06-30", "val": 120.0, "filed": "2025-08-01", "form": "10-Q"},
        {"start": "2025-07-01", "end": "2025-09-30", "val": 130.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 350.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-12-31", "val": 500.0, "filed": "2026-02-20", "form": "10-K"},
    ]
    cor_entries = [
        {"start": "2025-01-01", "end": "2025-03-31", "val": 40.0, "filed": "2025-05-01", "form": "10-Q"},
        {"start": "2025-04-01", "end": "2025-06-30", "val": 48.0, "filed": "2025-08-01", "form": "10-Q"},
        {"start": "2025-07-01", "end": "2025-09-30", "val": 52.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 140.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-12-31", "val": 200.0, "filed": "2026-02-20", "form": "10-K"},
    ]
    ni_entries = [
        {"start": "2025-01-01", "end": "2025-03-31", "val": 20.0, "filed": "2025-05-01", "form": "10-Q"},
        {"start": "2025-04-01", "end": "2025-06-30", "val": 25.0, "filed": "2025-08-01", "form": "10-Q"},
        {"start": "2025-07-01", "end": "2025-09-30", "val": 25.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 70.0, "filed": "2025-11-01", "form": "10-Q"},
        {"start": "2025-01-01", "end": "2025-12-31", "val": 100.0, "filed": "2026-02-20", "form": "10-K"},
    ]
    tax_entries = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 20.0, "filed": "2026-02-20", "form": "10-K"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 15.0, "filed": "2025-11-01", "form": "10-Q"},
    ]
    int_entries = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 10.0, "filed": "2026-02-20", "form": "10-K"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 7.0, "filed": "2025-11-01", "form": "10-Q"},
    ]
    ncfo_entries = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 140.0, "filed": "2026-02-20", "form": "10-K"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 100.0, "filed": "2025-11-01", "form": "10-Q"},
    ]
    capex_entries = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 30.0, "filed": "2026-02-20", "form": "10-K"},
        {"start": "2025-01-01", "end": "2025-09-30", "val": 20.0, "filed": "2025-11-01", "form": "10-Q"},
    ]
    assets_entries = [
        {"end": "2025-03-31", "val": 1000.0, "filed": "2025-05-01", "form": "10-Q"},
        {"end": "2025-06-30", "val": 1000.0, "filed": "2025-08-01", "form": "10-Q"},
        {"end": "2025-09-30", "val": 1000.0, "filed": "2025-11-01", "form": "10-Q"},
        {"end": "2025-12-31", "val": 1000.0, "filed": "2026-02-20", "form": "10-K"},
    ]
    debt_entries = [{"end": "2025-12-31", "val": 200.0, "filed": "2026-02-20", "form": "10-K"}]
    cash_entries = [{"end": "2025-12-31", "val": 100.0, "filed": "2026-02-20", "form": "10-K"}]
    pay_entries = [{"end": "2025-12-31", "val": 50.0, "filed": "2026-02-20", "form": "10-K"}]
    gw_entries = [{"end": "2025-12-31", "val": 150.0, "filed": "2026-02-20", "form": "10-K"}]
    eq_entries = [
        {"end": "2025-03-31", "val": 500.0, "filed": "2025-05-01", "form": "10-Q"},
        {"end": "2025-06-30", "val": 500.0, "filed": "2025-08-01", "form": "10-Q"},
        {"end": "2025-09-30", "val": 500.0, "filed": "2025-11-01", "form": "10-Q"},
        {"end": "2025-12-31", "val": 500.0, "filed": "2026-02-20", "form": "10-K"},
    ]
    sh_entries = [{"end": "2025-12-31", "val": 50.0, "filed": "2026-02-20", "form": "10-K"}]

    return {
        "facts": {
            "us-gaap": {
                "Revenues": _flow(rev_entries),
                "CostOfRevenue": _flow(cor_entries),
                "NetIncomeLoss": _flow(ni_entries),
                "IncomeTaxExpenseBenefit": _flow(tax_entries),
                "InterestExpense": _flow(int_entries),
                "NetCashProvidedByUsedInOperatingActivities": _flow(ncfo_entries),
                "PaymentsToAcquirePropertyPlantAndEquipment": _flow(capex_entries),
                "Assets": _flow(assets_entries),
                "LongTermDebt": _flow(debt_entries),
                "CashAndCashEquivalentsAtCarryingValue": _flow(cash_entries),
                "AccountsPayableCurrent": _flow(pay_entries),
                "Goodwill": _flow(gw_entries),
                "StockholdersEquity": _flow(eq_entries),
            },
            "dei": {
                "EntityCommonStockSharesOutstanding": {"units": {"shares": sh_entries}},
            },
        }
    }


def test_sf1_causality_q4_derivation_and_exact_signs() -> None:
    cf = _make_synthetic_companyfacts()
    px = pd.Series(
        [20.0, 22.0],
        index=pd.to_datetime(["2025-12-31", "2026-02-20"]),
    )
    df = parse_companyfacts_to_sf1("ACME", cf, min_date="2025-01-01", price_series=px)
    assert list(df.columns) == SF1_COLUMNS

    # 1. Strict AR vs MR causality on Q1 2025 restatement:
    q1_ar = df[(df["dimension"] == "ARQ") & (df["calendardate"] == date(2025, 3, 31))]
    q1_mr = df[(df["dimension"] == "MRQ") & (df["calendardate"] == date(2025, 3, 31))]
    assert float(q1_ar["revenue"].iloc[0]) == pytest.approx(100.0)
    assert q1_ar["date"].iloc[0] == date(2025, 5, 1)  # filing date
    assert float(q1_mr["revenue"].iloc[0]) == pytest.approx(110.0)
    assert q1_mr["date"].iloc[0] == date(2025, 3, 31)  # reportperiod

    # 2. Q4 2025 derived cleanly as FY (500) - 9M (350) = 150
    q4_ar = df[(df["dimension"] == "ARQ") & (df["calendardate"] == date(2025, 12, 31))]
    assert float(q4_ar["revenue"].iloc[0]) == pytest.approx(150.0)
    assert float(q4_ar["capex"].iloc[0]) == pytest.approx(-10.0)  # negative outflow!
    assert float(q4_ar["fcf"].iloc[0]) == pytest.approx(30.0)     # 40 + (-10)
    assert np.isnan(float(q4_ar["roic"].iloc[0]))                 # NaN on quarterly

    # 3. FY / ART exact formulas
    art = df[(df["dimension"] == "ART") & (df["calendardate"] == date(2025, 12, 31))]
    assert float(art["revenue"].iloc[0]) == pytest.approx(500.0)
    assert float(art["gp"].iloc[0]) == pytest.approx(300.0)
    assert float(art["ebit"].iloc[0]) == pytest.approx(130.0)     # 100 + 20 + 10
    assert float(art["capex"].iloc[0]) == pytest.approx(-30.0)
    assert float(art["fcf"].iloc[0]) == pytest.approx(110.0)      # 140 - 30
    # invcap = debt(200) + assets(1000) - intangibles(150) - cash(100) - payables(50) [unclassified BS fallback] = 900
    assert float(art["invcap"].iloc[0]) == pytest.approx(900.0)
    assert float(art["marketcap"].iloc[0]) == pytest.approx(1100.0)  # 50 * 22
    assert float(art["ev"].iloc[0]) == pytest.approx(1200.0)         # 1100 + 200 - 100
    assert float(art["roe"].iloc[0]) == pytest.approx(0.20)          # 100 / 500
    assert float(art["roa"].iloc[0]) == pytest.approx(0.10)          # 100 / 1000
    assert np.isfinite(float(art["roic"].iloc[0]))
    # ARQ carries concurrent TTM pe/ps/evebit/evebitda matching Sharadar
    assert float(q4_ar["pe"].iloc[0]) == pytest.approx(11.0)         # 1100 / 100
