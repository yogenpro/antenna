"""Option A US Domestic Core SF1 parser (SEC XBRL companyfacts -> 112-col Sharadar SF1).

Emits all 112 Sharadar SF1 columns in exact schema order across all 6 dimensions:
  ARQ (As-Reported Quarterly), ART (As-Reported TTM), ARY (As-Reported Annual),
  MRQ (Most-Recent-Reported Quarterly), MRT (Most-Recent TTM), MRY (Most-Recent Annual).

Key Sharadar conventions verified against real Sharadar SF1 archives:
- `date` = SEC filing date for AR*; `date` = reportperiod for MR*.
- `capex` is NEGATIVE (cash outflow); `fcf = ncfo + capex` (= ncfo - abs(capex)).
- `ebt = netinc + taxexp`, `ebit = netinc + taxexp + intexp` (fallback opinc),
  `ebitda = ebit + depamor`.
- `invcap = debt + assets - intangibles - cashneq - payables`.
- `assetsavg`, `equityavg`, `invcapavg`, `roa`, `roe`, `roic`, `assetturnover` are populated
  for ART/MRT/ARY/MRY and left NaN for ARQ/MRQ.
- `marketcap` and `ev` are in USD dollars (NOT millions — DAILY uses millions).
- Per-share and share-count fields are normalized to filing-date/report-date split basis
  here; Gold applies post-cutoff split factors seamlessly across all history.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

SF1_COLUMNS = [
    "ticker", "dimension", "calendardate", "date", "reportperiod", "fiscalperiod", "lastupdated",
    "accoci", "assets", "assetsavg", "assetsc", "assetsnc", "assetturnover", "bvps", "capex",
    "cashneq", "cashnequsd", "cor", "consolinc", "currentratio", "de", "debt", "debtc", "debtnc",
    "debtusd", "deferredrev", "depamor", "deposits", "divyield", "dps", "ebit", "ebitda",
    "ebitdamargin", "ebitdausd", "ebitusd", "ebt", "eps", "epsdil", "epsusd", "equity",
    "equityavg", "equityusd", "ev", "evebit", "evebitda", "fcf", "fcfps", "fxusd", "gp",
    "grossmargin", "intangibles", "intexp", "invcap", "invcapavg", "inventory", "investments",
    "investmentsc", "investmentsnc", "liabilities", "liabilitiesc", "liabilitiesnc", "marketcap",
    "ncf", "ncfbus", "ncfcommon", "ncfdebt", "ncfdiv", "ncff", "ncfi", "ncfinv", "ncfo", "ncfx",
    "netinc", "netinccmn", "netinccmnusd", "netincdis", "netincnci", "netmargin", "opex", "opinc",
    "payables", "payoutratio", "pb", "pe", "pe1", "ppnenet", "prefdivis", "price", "ps", "ps1",
    "receivables", "retearn", "revenue", "revenueusd", "rnd", "roa", "roe", "roic", "ros",
    "sbcomp", "sgna", "sharefactor", "sharesbas", "shareswa", "shareswadil", "sps", "tangibles",
    "taxassets", "taxexp", "taxliabilities", "tbvps", "workingcapital",
]

ALLOWED_FORMS = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A"})

# Priority-ordered US-GAAP XBRL tags per Sharadar flow concept.
FLOW_TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
        "RevenuesNetOfInterestExpense",
        "InterestAndDividendIncomeOperating",
        "TotalRevenuesAndOtherIncome",
        "RegulatedAndUnregulatedOperatingRevenue",
    ),
    "cor": (
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
        "CostOfServices",
        "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization",
        "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization",
        "DirectOperatingCosts",
    ),
    "gp": ("GrossProfit",),
    "rnd": (
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    ),
    "sgna": (
        "SellingGeneralAndAdministrativeExpense",
        "GeneralAndAdministrativeExpense",
        "SellingAndMarketingExpense",
    ),
    "opex": (
        "OperatingExpenses",
    ),
    "opinc": (
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    "intexp": (
        "InterestExpense",
        "InterestExpenseDebt",
        "InterestExpenseNonoperating",
        "InterestAndDebtExpense",
    ),
    "taxexp": ("IncomeTaxExpenseBenefit",),
    "consolinc": (
        "ProfitLoss",
        "NetIncomeLoss",
    ),
    "netinc": (
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ),
    "netinccmn": (
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "NetIncomeLoss",
    ),
    "netincdis": (
        "IncomeLossFromDiscontinuedOperationsNetOfTax",
        "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
    ),
    "netincnci": ("NetIncomeLossAttributableToNoncontrollingInterest",),
    "prefdivis": (
        "PreferredStockDividendsIncomeStatementImpact",
        "PreferredStockDividendsAndOtherAdjustments",
    ),
    "eps": (
        "EarningsPerShareBasic",
        "EarningsPerShareDiluted",
    ),
    "epsdil": (
        "EarningsPerShareDiluted",
        "EarningsPerShareBasic",
    ),
    "shareswa": (
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ),
    "shareswadil": (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
    ),
    "ncfo": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "ncfi": (
        "NetCashProvidedByUsedInInvestingActivities",
        "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
    ),
    "ncff": (
        "NetCashProvidedByUsedInFinancingActivities",
        "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations",
    ),
    "ncf": (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "CashAndCashEquivalentsPeriodIncreaseDecrease",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
    ),
    "capex_pos": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresIncurredButNotYetPaid",
    ),
    "depamor": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "Depreciation",
        "DepreciationAmortizationAndAccretionNet",
    ),
    "sbcomp": (
        "ShareBasedCompensation",
        "AllocatedShareBasedCompensationExpense",
    ),
    "ncfdiv_pos": (
        "PaymentsOfDividendsCommonStock",
        "PaymentsOfDividends",
        "PaymentsOfOrdinaryDividends",
    ),
    "dps": (
        "CommonStockDividendsPerShareDeclared",
        "CommonStockDividendsPerShareCashPaid",
    ),
}

INSTANT_TAGS: dict[str, tuple[str, ...]] = {
    "assets": ("Assets",),
    "assetsc": ("AssetsCurrent",),
    "assetsnc": ("AssetsNoncurrent",),
    "cashneq": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsAndShortTermInvestments",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash",
    ),
    "receivables": (
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent",
    ),
    "inventory": (
        "InventoryNet",
        "InventoryFinishedGoodsNetOfReserves",
    ),
    "ppnenet": (
        "PropertyPlantAndEquipmentNet",
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAssetAfterAccumulatedDepreciationAndAmortization",
    ),
    "goodwill": ("Goodwill",),
    "intangibles_ex_gw": (
        "IntangibleAssetsNetExcludingGoodwill",
        "FiniteLivedIntangibleAssetsNet",
    ),
    "intangibles_tot": ("IntangibleAssetsNetIncludingGoodwill",),
    "liabilities": ("Liabilities",),
    "liabilitiesc": ("LiabilitiesCurrent",),
    "liabilitiesnc": ("LiabilitiesNoncurrent",),
    "payables": (
        "AccountsPayableCurrent",
        "AccountsPayableAndAccruedLiabilitiesCurrent",
        "AccountsPayableTradeCurrent",
    ),
    "debtc": (
        "DebtCurrent",
        "ShortTermBorrowings",
        "LongTermDebtCurrent",
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "CommercialPaper",
        "OtherShortTermBorrowings",
    ),
    "debtnc": (
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "UnsecuredLongTermDebt",
        "LongTermNotesPayable",
        "LongTermDebt",
    ),
    "debt_tot": (
        "DebtLongtermAndShorttermCombinedAmount",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "DebtAndCapitalLeaseObligations",
        "LongTermDebt",
        "DebtInstrumentCarryingAmount",
    ),
    "op_lease_c": ("OperatingLeaseLiabilityCurrent",),
    "op_lease_nc": ("OperatingLeaseLiabilityNoncurrent",),
    "op_lease_tot": ("OperatingLeaseLiability",),
    "fin_lease_c": ("FinanceLeaseLiabilityCurrent",),
    "fin_lease_nc": ("FinanceLeaseLiabilityNoncurrent",),
    "fin_lease_tot": ("FinanceLeaseLiability",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "PartnersCapital",
    ),
    "retearn": ("RetainedEarningsAccumulatedDeficit",),
    "accoci": ("AccumulatedOtherComprehensiveIncomeLossNetOfTax",),
    "deferredrev": (
        "ContractWithCustomerLiabilityCurrent",
        "DeferredRevenueCurrent",
        "DeferredRevenue",
    ),
    "deposits": ("Deposits",),
    "shares_inst": ("CommonStockSharesOutstanding",),
}


def _collect_facts(
    facts_root: dict[str, Any],
    taxonomy: str,
    tag_names: tuple[str, ...],
    unit_prefs: tuple[str, ...],
    min_end: str = "2020-01-01",
) -> list[dict[str, Any]]:
    tax = facts_root.get(taxonomy, {})
    out: list[dict[str, Any]] = []
    for priority, tag in enumerate(tag_names):
        node = tax.get(tag)
        if not node:
            continue
        units = node.get("units") or {}
        chosen = None
        for u in unit_prefs:
            if u in units and units[u]:
                chosen = units[u]
                break
        if chosen is None:
            for u, rows in units.items():
                if rows and (
                    ("USD" in u and "USD" in unit_prefs[0])
                    or ("shares" in u.lower() and "shares" in unit_prefs[0].lower())
                ):
                    chosen = rows
                    break
        if not chosen:
            continue
        for r in chosen:
            form = r.get("form", "")
            filed = r.get("filed", "")
            end = r.get("end", "")
            val = r.get("val")
            if form not in ALLOWED_FORMS or not filed or not end or end < min_end or val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(fval):
                continue
            out.append(
                {
                    "priority": priority,
                    "tag": tag,
                    "filed": filed[:10],
                    "form": form,
                    "start": str(r["start"])[:10] if r.get("start") else None,
                    "end": end[:10],
                    "fy": r.get("fy"),
                    "fp": r.get("fp"),
                    "val": fval,
                }
            )
    return out


def _calendar_quarter(end_ts: pd.Timestamp) -> pd.Period:
    """Map fiscal period end to Sharadar normalized calendardate quarter."""
    return pd.Timestamp(end_ts.date() - timedelta(days=15)).to_period("Q")


def _calendar_date(q: pd.Period) -> date:
    return q.end_time.date()


def _extract_flow_books(
    records: list[dict[str, Any]],
    *,
    as_of_filed: str | None,
    additive: bool = True,
) -> tuple[dict[pd.Period, tuple[pd.Timestamp, float, str]], dict[pd.Period, tuple[pd.Timestamp, float, str]]]:
    """Build standalone quarterly book AND annual FY book (filtered by filed <= as_of_filed if AR).

    Set `additive=False` for weighted-average share counts (`shareswa`, `shareswadil`) so
    YTD subtraction (6M - Q1, 9M - 6M, FY - 9M) is never applied to non-additive averages!
    """
    if not records:
        return {}, {}

    best_by_span: dict[tuple[str, str], tuple[int, str, float, str]] = {}
    for r in records:
        if not r["start"]:
            continue
        if as_of_filed is not None and r["filed"] > as_of_filed:
            continue
        key = (r["start"], r["end"])
        cur = best_by_span.get(key)
        # Prefer highest-priority tag; within same priority prefer newest filing (restatement in window)
        if cur is None or (r["priority"] < cur[0]) or (r["priority"] == cur[0] and r["filed"] >= cur[1]):
            best_by_span[key] = (r["priority"], r["filed"], r["val"], r["form"])

    q_book: dict[pd.Period, tuple[int, pd.Timestamp, float, str]] = {}
    fy_book: dict[pd.Period, tuple[int, pd.Timestamp, float, str]] = {}
    span_3m: dict[tuple[pd.Timestamp, pd.Timestamp], tuple[float, str, int]] = {}
    ytd_6m: list[tuple[pd.Timestamp, pd.Timestamp, float, str, int]] = []
    ytd_9m: list[tuple[pd.Timestamp, pd.Timestamp, float, str, int]] = []
    fy_12m: list[tuple[pd.Timestamp, pd.Timestamp, float, str, int]] = []

    for (s_str, e_str), (prio, f_str, val, _form) in best_by_span.items():
        s_ts, e_ts = pd.Timestamp(s_str), pd.Timestamp(e_str)
        days = (e_ts - s_ts).days
        if 70 <= days <= 115:
            q = _calendar_quarter(e_ts)
            cur = q_book.get(q)
            if cur is None or (prio < cur[0]) or (prio == cur[0] and f_str >= cur[3]):
                q_book[q] = (prio, e_ts, val, f_str)
            span_3m[(s_ts, e_ts)] = (val, f_str, prio)
        elif 160 <= days <= 205:
            ytd_6m.append((s_ts, e_ts, val, f_str, prio))
        elif 250 <= days <= 295:
            ytd_9m.append((s_ts, e_ts, val, f_str, prio))
        elif 340 <= days <= 385:
            fy_12m.append((s_ts, e_ts, val, f_str, prio))
            q_end = _calendar_quarter(e_ts)
            cur = fy_book.get(q_end)
            if cur is None or (prio < cur[0]) or (prio == cur[0] and f_str >= cur[3]):
                fy_book[q_end] = (prio, e_ts, val, f_str)

    if not additive:
        # For non-additive weighted-average share counts, use YTD/FY directly if standalone Q missing
        for _s, e_ts, val, f_str, prio in sorted(ytd_6m + ytd_9m + fy_12m, key=lambda x: (x[4], x[1])):
            q = _calendar_quarter(e_ts)
            if q not in q_book:
                q_book[q] = (prio + 10, e_ts, val, f_str)
        return (
            {q: (e_ts, val, f_str) for q, (_p, e_ts, val, f_str) in q_book.items()},
            {q: (e_ts, val, f_str) for q, (_p, e_ts, val, f_str) in fy_book.items()},
        )

    def _find_ytd(cands, target_start: pd.Timestamp, min_d: int, max_d: int):
        matches = [
            c for c in cands
            if abs((c[0] - target_start).days) <= 6 and min_d <= (c[1] - c[0]).days <= max_d
        ]
        if not matches:
            return None
        matches.sort(key=lambda x: (x[4], -pd.Timestamp(x[3]).value))
        return matches[0]

    # Derive Q2 from 6M - Q1
    for s6, e6, v6, f6, p6 in sorted(ytd_6m, key=lambda x: (x[4], x[1])):
        q2 = _calendar_quarter(e6)
        if q2 in q_book:
            continue
        q1s = [
            (e1, v1, f1, p1)
            for (s1, e1), (v1, f1, p1) in span_3m.items()
            if abs((s1 - s6).days) <= 6 and 70 <= (e6 - e1).days <= 115
        ]
        if q1s:
            q1s.sort(key=lambda x: (x[3], -pd.Timestamp(x[2]).value))
            _, v1, f1, _ = q1s[0]
            q_book[q2] = (p6 + 10, e6, v6 - v1, max(f6, f1))

    # Derive Q3 from 9M - 6M
    for s9, e9, v9, f9, p9 in sorted(ytd_9m, key=lambda x: (x[4], x[1])):
        q3 = _calendar_quarter(e9)
        if q3 in q_book:
            continue
        m6 = _find_ytd(ytd_6m, s9, 160, 205)
        if m6 is not None and 70 <= (e9 - m6[1]).days <= 115:
            q_book[q3] = (p9 + 10, e9, v9 - m6[2], max(f9, m6[3]))

    # Derive Q4 from FY - 9M (preferred) or FY - (Q1+Q2+Q3)
    for sfy, efy, vfy, ffy, pfy in sorted(fy_12m, key=lambda x: (x[4], x[1])):
        q4 = _calendar_quarter(efy)
        if q4 in q_book:
            continue
        m9 = _find_ytd(ytd_9m, sfy, 250, 295)
        if m9 is not None and 70 <= (efy - m9[1]).days <= 115:
            q_book[q4] = (pfy + 10, efy, vfy - m9[2], max(ffy, m9[3]))
        else:
            priors = [q4 - 3, q4 - 2, q4 - 1]
            if all(pq in q_book for pq in priors):
                qsum = sum(q_book[pq][2] for pq in priors)
                maxf = max([ffy] + [q_book[pq][3] for pq in priors])
                q_book[q4] = (pfy + 20, efy, vfy - qsum, maxf)

    return (
        {q: (e_ts, val, f_str) for q, (_p, e_ts, val, f_str) in q_book.items()},
        {q: (e_ts, val, f_str) for q, (_p, e_ts, val, f_str) in fy_book.items()},
    )


def _extract_instant_book(
    records: list[dict[str, Any]],
    *,
    as_of_filed: str | None,
) -> dict[pd.Period, tuple[pd.Timestamp, float, str]]:
    """Map calendar quarter -> latest instant balance-sheet fact at that period end."""
    best: dict[pd.Period, tuple[int, str, pd.Timestamp, float, str]] = {}
    for r in records:
        if as_of_filed is not None and r["filed"] > as_of_filed:
            continue
        e_ts = pd.Timestamp(r["end"])
        q = _calendar_quarter(e_ts)
        cur = best.get(q)
        if cur is None or (r["priority"] < cur[0]) or (r["priority"] == cur[0] and r["filed"] >= cur[1]):
            best[q] = (r["priority"], r["filed"], e_ts, r["val"], r["filed"])
    return {q: (e_ts, val, f_str) for q, (_p, _f, e_ts, val, f_str) in best.items()}


def _safe_div(num: float, den: float) -> float:
    if not (np.isfinite(num) and np.isfinite(den)) or den == 0.0:
        return np.nan
    return float(num / den)


def _lookup_price(
    price_series: pd.Series | None,
    target_date: date,
) -> float:
    if price_series is None or price_series.empty:
        return np.nan
    ts = pd.Timestamp(target_date)
    idx = price_series.index.searchsorted(ts, side="right") - 1
    if idx < 0:
        return np.nan
    # Refuse prices more than 14 days stale
    if (ts - price_series.index[idx]).days > 14:
        return np.nan
    val = float(price_series.iloc[idx])
    return val if np.isfinite(val) and val > 0 else np.nan


def parse_companyfacts_to_sf1(
    ticker: str,
    companyfacts: dict[str, Any],
    *,
    min_date: str = "2024-01-01",
    max_date: str | None = None,
    min_filed_date: str | None = None,
    price_series: pd.Series | None = None,
    lastupdated: date | None = None,
) -> pd.DataFrame:
    """Parse one US domestic issuer's XBRL companyfacts JSON into all 6 Sharadar SF1 dimensions.

    Parameters
    ----------
    ticker : Canonical Sharadar ticker.
    companyfacts : Parsed JSON from SEC EDGAR companyfacts/CIK*.json.
    min_date : Keep output rows with `date >= min_date` (when `min_filed_date` is None).
    max_date : Optional upper bound on `date` (or filing date when `min_filed_date` is set).
    min_filed_date : Optional lower bound on initial 10-K/10-Q filing date (`ar_filed_s`).
        When set (incremental sync mode), emits BOTH `AR*` (`date = filed`) and `MR*`
        (`date = reportperiod`) for every quarter filed in `[min_filed_date, max_date]`.
    price_series : Optional pd.Series indexed by pd.Timestamp of close prices (unadjusted or
        split-aligned to the filing/report date) for computing price/marketcap/ev/pe/pb/ps.
    """
    facts = companyfacts.get("facts") or {}
    if "us-gaap" not in facts:
        return pd.DataFrame(columns=SF1_COLUMNS)

    # Pull raw facts with a 2-year warm-up buffer before min_date for TTM & 4Q averages
    anchor_date = min_filed_date or min_date
    warm_end = (date.fromisoformat(anchor_date[:10]) - timedelta(days=760)).isoformat()

    flow_raw: dict[str, list[dict[str, Any]]] = {}
    for name, tags in FLOW_TAGS.items():
        if name in ("eps", "epsdil", "dps"):
            units = ("USD/shares",)
        elif name in ("shareswa", "shareswadil"):
            units = ("shares",)
        else:
            units = ("USD",)
        flow_raw[name] = _collect_facts(facts, "us-gaap", tags, units, min_end=warm_end)

    inst_raw: dict[str, list[dict[str, Any]]] = {}
    for name, tags in INSTANT_TAGS.items():
        units = ("shares",) if name == "shares_inst" else ("USD",)
        inst_raw[name] = _collect_facts(facts, "us-gaap", tags, units, min_end=warm_end)

    dei_shares = _collect_facts(
        facts, "dei", ("EntityCommonStockSharesOutstanding",), ("shares",), min_end=warm_end
    )

    # Discover all (quarter, initial_filing_date, reportperiod, is_fy) events from core income/balance tags
    mr_rev_q, mr_rev_fy = _extract_flow_books(flow_raw["revenue"], as_of_filed=None)
    mr_ni_q, mr_ni_fy = _extract_flow_books(flow_raw["netinc"], as_of_filed=None)
    mr_assets = _extract_instant_book(inst_raw["assets"], as_of_filed=None)

    all_quarters = sorted(set(mr_rev_q) | set(mr_ni_q) | set(mr_assets))
    if not all_quarters:
        return pd.DataFrame(columns=SF1_COLUMNS)

    # For each quarter, determine its first (As-Reported) filing date and reportperiod
    # from the earliest 10-Q/10-K filing covering that quarter's end date!
    q_first_filing: dict[pd.Period, tuple[str, pd.Timestamp, bool]] = {}
    for rec_list in (flow_raw["revenue"], flow_raw["netinc"], inst_raw["assets"]):
        for r in rec_list:
            if r["form"] not in ("10-K", "10-Q"):
                continue
            e_ts = pd.Timestamp(r["end"])
            # Only consider filings within 150 days after period end (skip comparative prior-year rows!)
            if (pd.Timestamp(r["filed"]) - e_ts).days > 150 or (pd.Timestamp(r["filed"]) - e_ts).days < 0:
                continue
            q = _calendar_quarter(e_ts)
            is_10k = r["form"] == "10-K"
            cur = q_first_filing.get(q)
            if cur is None or r["filed"] < cur[0]:
                q_first_filing[q] = (r["filed"], e_ts, is_10k)
            elif r["filed"] == cur[0] and is_10k and not cur[2]:
                q_first_filing[q] = (r["filed"], e_ts, True)

    upd_date = lastupdated or date.today()
    out_rows: list[dict[str, Any]] = []

    def _build_dim_rows(mode: str) -> None:
        """mode == 'AR' (strict point-in-time per filing) or 'MR' (latest restated)."""
        # For MR we can extract books once; for AR we extract per filing date
        if mode == "MR":
            mr_flow_q: dict[str, dict[pd.Period, tuple[pd.Timestamp, float, str]]] = {}
            mr_flow_fy: dict[str, dict[pd.Period, tuple[pd.Timestamp, float, str]]] = {}
            for k in FLOW_TAGS:
                mr_flow_q[k], mr_flow_fy[k] = _extract_flow_books(
                    flow_raw[k],
                    as_of_filed=None,
                    additive=(k not in ("shareswa", "shareswadil")),
                )
            mr_inst = {k: _extract_instant_book(inst_raw[k], as_of_filed=None) for k in INSTANT_TAGS}
            mr_dei = _extract_instant_book(dei_shares, as_of_filed=None)

        for q in all_quarters:
            if q not in q_first_filing:
                continue
            ar_filed_s, rep_ts, is_fy_q = q_first_filing[q]
            rep_date = rep_ts.date()
            row_date_s = ar_filed_s if mode == "AR" else rep_date.isoformat()
            if min_filed_date is not None:
                if ar_filed_s < min_filed_date:
                    continue
                if max_date and ar_filed_s > max_date:
                    continue
            else:
                if row_date_s < min_date:
                    continue
                if max_date and row_date_s > max_date:
                    continue

            if mode == "AR":
                f_q: dict[str, dict[pd.Period, tuple[pd.Timestamp, float, str]]] = {}
                f_fy: dict[str, dict[pd.Period, tuple[pd.Timestamp, float, str]]] = {}
                for k in FLOW_TAGS:
                    f_q[k], f_fy[k] = _extract_flow_books(
                        flow_raw[k],
                        as_of_filed=ar_filed_s,
                        additive=(k not in ("shareswa", "shareswadil")),
                    )
                inst = {k: _extract_instant_book(inst_raw[k], as_of_filed=ar_filed_s) for k in INSTANT_TAGS}
                dei = _extract_instant_book(dei_shares, as_of_filed=ar_filed_s)
            else:
                f_q, f_fy, inst, dei = mr_flow_q, mr_flow_fy, mr_inst, mr_dei

            cal_date = _calendar_date(q)
            row_date = date.fromisoformat(row_date_s)
            px = _lookup_price(price_series, row_date)

            def _inst_at(name: str, q_target: pd.Period, _inst=inst) -> float:
                entry = _inst[name].get(q_target)
                return float(entry[1]) if entry is not None else np.nan

            def _bs_snapshot(q_target: pd.Period) -> dict[str, float]:
                assets = _inst_at("assets", q_target)
                assetsc = _inst_at("assetsc", q_target)
                assetsnc = _inst_at("assetsnc", q_target)
                if not np.isfinite(assetsnc) and np.isfinite(assets) and np.isfinite(assetsc):
                    assetsnc = assets - assetsc

                cashneq = _inst_at("cashneq", q_target)
                receivables = _inst_at("receivables", q_target)
                inventory = _inst_at("inventory", q_target)
                ppnenet = _inst_at("ppnenet", q_target)

                gw = _inst_at("goodwill", q_target)
                intang_ex = _inst_at("intangibles_ex_gw", q_target)
                intang_tot = _inst_at("intangibles_tot", q_target)
                if np.isfinite(gw) or np.isfinite(intang_ex):
                    intangibles = (gw if np.isfinite(gw) else 0.0) + (intang_ex if np.isfinite(intang_ex) else 0.0)
                elif np.isfinite(intang_tot):
                    intangibles = intang_tot
                else:
                    intangibles = 0.0 if np.isfinite(assets) else np.nan

                liabilities = _inst_at("liabilities", q_target)
                liabilitiesc = _inst_at("liabilitiesc", q_target)
                liabilitiesnc = _inst_at("liabilitiesnc", q_target)
                if not np.isfinite(liabilitiesnc) and np.isfinite(liabilities) and np.isfinite(liabilitiesc):
                    liabilitiesnc = liabilities - liabilitiesc

                payables = _inst_at("payables", q_target)
                debtc_raw = _inst_at("debtc", q_target)
                debtnc_raw = _inst_at("debtnc", q_target)
                debt_tot = _inst_at("debt_tot", q_target)

                # Operating & finance leases (included in Sharadar's exact debt definition!)
                op_lc = _inst_at("op_lease_c", q_target)
                op_lnc = _inst_at("op_lease_nc", q_target)
                op_ltot = _inst_at("op_lease_tot", q_target)
                op_lease_c = op_lc if np.isfinite(op_lc) else 0.0
                if np.isfinite(op_lc) or np.isfinite(op_lnc):
                    op_lease = op_lease_c + (op_lnc if np.isfinite(op_lnc) else 0.0)
                elif np.isfinite(op_ltot):
                    op_lease = op_ltot
                else:
                    op_lease = 0.0

                fin_lc = _inst_at("fin_lease_c", q_target)
                fin_lnc = _inst_at("fin_lease_nc", q_target)
                fin_ltot = _inst_at("fin_lease_tot", q_target)
                fin_lease_c = fin_lc if np.isfinite(fin_lc) else 0.0
                if np.isfinite(fin_lc) or np.isfinite(fin_lnc):
                    fin_lease = fin_lease_c + (fin_lnc if np.isfinite(fin_lnc) else 0.0)
                elif np.isfinite(fin_ltot):
                    fin_lease = fin_ltot
                else:
                    fin_lease = 0.0

                parts_debt = (debtc_raw if np.isfinite(debtc_raw) else 0.0) + (
                    debtnc_raw if np.isfinite(debtnc_raw) else 0.0
                )
                if np.isfinite(debt_tot) and (
                    not np.isfinite(debtnc_raw) or debt_tot > parts_debt * 1.02
                ):
                    core_debt = debt_tot
                elif np.isfinite(debtc_raw) or np.isfinite(debtnc_raw):
                    core_debt = parts_debt
                else:
                    core_debt = 0.0 if np.isfinite(assets) else np.nan

                if np.isfinite(core_debt):
                    debt = core_debt + op_lease + fin_lease
                    debtc = (debtc_raw if np.isfinite(debtc_raw) else 0.0) + op_lease_c + fin_lease_c
                    debtnc = max(0.0, debt - debtc)
                else:
                    debt, debtc, debtnc = np.nan, np.nan, np.nan

                equity = _inst_at("equity", q_target)
                if not np.isfinite(equity) and np.isfinite(assets) and np.isfinite(liabilities):
                    equity = assets - liabilities
                if not np.isfinite(liabilities) and np.isfinite(assets) and np.isfinite(equity):
                    liabilities = assets - equity

                retearn = _inst_at("retearn", q_target)
                accoci = _inst_at("accoci", q_target)
                deferredrev = _inst_at("deferredrev", q_target)
                deposits = _inst_at("deposits", q_target)

                # Sharadar exact documented invcap: debt + assets - intangibles - cashneq - liabilitiesc
                if np.isfinite(assets):
                    liab_sub = (
                        liabilitiesc
                        if np.isfinite(liabilitiesc)
                        else (payables if np.isfinite(payables) else 0.0)
                    )
                    invcap = (
                        (debt if np.isfinite(debt) else 0.0)
                        + assets
                        - (intangibles if np.isfinite(intangibles) else 0.0)
                        - (cashneq if np.isfinite(cashneq) else 0.0)
                        - liab_sub
                    )
                    if invcap <= 0 and np.isfinite(equity):
                        alt = (debt if np.isfinite(debt) else 0.0) + equity - (cashneq if np.isfinite(cashneq) else 0.0)
                        if alt > 0:
                            invcap = alt
                else:
                    invcap = np.nan

                tangibles = assets - (intangibles if np.isfinite(intangibles) else 0.0) if np.isfinite(assets) else np.nan
                wc = assetsc - liabilitiesc if (np.isfinite(assetsc) and np.isfinite(liabilitiesc)) else np.nan

                return {
                    "assets": assets,
                    "assetsc": assetsc,
                    "assetsnc": assetsnc,
                    "cashneq": cashneq,
                    "receivables": receivables,
                    "inventory": inventory,
                    "ppnenet": ppnenet,
                    "intangibles": intangibles,
                    "liabilities": liabilities,
                    "liabilitiesc": liabilitiesc,
                    "liabilitiesnc": liabilitiesnc,
                    "payables": payables,
                    "debtc": debtc,
                    "debtnc": debtnc,
                    "debt": debt,
                    "equity": equity,
                    "retearn": retearn,
                    "accoci": accoci,
                    "deferredrev": deferredrev,
                    "deposits": deposits,
                    "invcap": invcap,
                    "tangibles": tangibles,
                    "workingcapital": wc,
                }

            bs = _bs_snapshot(q)

            # Cover-page shares outstanding (`sharesbas`) with multi-class guard
            sh_dei = dei[q][1] if q in dei else (dei[q + 1][1] if (q + 1) in dei and mode == "AR" else np.nan)
            if not np.isfinite(sh_dei) and dei:
                # Latest DEI cover-page share count within 60 days of row_date
                valid_dei = [
                    (e_ts, val)
                    for _dq, (e_ts, val, f_s) in dei.items()
                    if abs((e_ts - rep_ts).days) <= 75 and (mode == "MR" or f_s <= ar_filed_s)
                ]
                if valid_dei:
                    valid_dei.sort(key=lambda x: x[0])
                    sh_dei = float(valid_dei[-1][1])
            sh_inst = _inst_at("shares_inst", q)
            sh_wa_q = float(f_q["shareswa"][q][1]) if q in f_q["shareswa"] else np.nan
            sh_wadil_q = float(f_q["shareswadil"][q][1]) if q in f_q["shareswadil"] else np.nan

            base_sh = sh_dei if (np.isfinite(sh_dei) and sh_dei > 0) else (sh_inst if (np.isfinite(sh_inst) and sh_inst > 0) else np.nan)
            if np.isfinite(sh_wa_q) and sh_wa_q > 0 and (not np.isfinite(base_sh) or sh_wa_q > base_sh * 1.15):
                sharesbas = sh_wa_q
            else:
                sharesbas = base_sh

            def _flow_val(
                name: str,
                dim_suffix: str,
                _f_q=f_q,
                _f_fy=f_fy,
                _q=q,
            ) -> float:
                if dim_suffix == "Q":
                    e = _f_q[name].get(_q)
                    return float(e[1]) if e is not None else np.nan
                if dim_suffix == "Y":
                    e = _f_fy[name].get(_q)
                    if e is not None:
                        return float(e[1])
                # T (TTM) or Y fallback: exact FY if available at q, else sum 4 quarters
                if dim_suffix == "T" and _q in _f_fy[name]:
                    return float(_f_fy[name][_q][1])
                qs = [_q - i for i in range(4)]
                if all(qq in _f_q[name] for qq in qs):
                    if name in ("shareswa", "shareswadil"):
                        return float(np.mean([_f_q[name][qq][1] for qq in qs]))
                    return float(sum(_f_q[name][qq][1] for qq in qs))
                return np.nan

            has_ttm = (
                q in f_fy["revenue"]
                or q in f_fy["netinc"]
                or all((q - i) in f_q["revenue"] for i in range(4))
                or all((q - i) in f_q["netinc"] for i in range(4))
            )
            dims_to_emit = (
                ["Q"]
                + (["T"] if has_ttm else [])
                + (["Y"] if is_fy_q or q in f_fy["revenue"] or q in f_fy["netinc"] else [])
            )

            for suf in dims_to_emit:
                dim = f"{mode}{suf}"
                rev = _flow_val("revenue", suf)
                cor = _flow_val("cor", suf)
                gp = _flow_val("gp", suf)
                # Prefer direct GrossProfit to derive exact cor = rev - gp (avoids partial-segment COGS tags!)
                if np.isfinite(gp) and np.isfinite(rev):
                    cor = rev - gp
                elif not np.isfinite(gp):
                    if np.isfinite(rev) and np.isfinite(cor):
                        gp = rev - cor
                    elif np.isfinite(rev):
                        gp = rev
                        cor = 0.0

                rnd = _flow_val("rnd", suf)
                sgna = _flow_val("sgna", suf)
                opinc = _flow_val("opinc", suf)
                opex_tag = _flow_val("opex", suf)
                # Sharadar opex strictly excludes CoR! Derive gp - opinc whenever both exist
                if np.isfinite(gp) and np.isfinite(opinc):
                    opex = gp - opinc
                elif np.isfinite(opex_tag):
                    opex = opex_tag
                elif np.isfinite(rnd) or np.isfinite(sgna):
                    opex = (rnd if np.isfinite(rnd) else 0.0) + (sgna if np.isfinite(sgna) else 0.0)
                else:
                    opex = np.nan

                intexp = _flow_val("intexp", suf)
                taxexp = _flow_val("taxexp", suf)
                consolinc = _flow_val("consolinc", suf)
                netinc = _flow_val("netinc", suf)
                netinccmn = _flow_val("netinccmn", suf)
                if not np.isfinite(netinccmn):
                    netinccmn = netinc
                netincdis = _flow_val("netincdis", suf)
                netincnci = _flow_val("netincnci", suf)
                prefdivis = _flow_val("prefdivis", suf)

                # Sharadar formulas: ebt = netinc + taxexp; ebit = netinc + taxexp + intexp
                if np.isfinite(netinc) and np.isfinite(taxexp):
                    ebt = netinc + taxexp
                    ebit = ebt + (intexp if np.isfinite(intexp) else 0.0)
                elif np.isfinite(opinc):
                    ebit = opinc
                    ebt = opinc - (intexp if np.isfinite(intexp) else 0.0)
                else:
                    ebit, ebt = np.nan, np.nan

                depamor = _flow_val("depamor", suf)
                ebitda = ebit + depamor if (np.isfinite(ebit) and np.isfinite(depamor)) else ebit

                eps = _flow_val("eps", suf)
                epsdil = _flow_val("epsdil", suf)
                sh_wa = _flow_val("shareswa", suf)
                if not np.isfinite(sh_wa):
                    sh_wa = sh_wa_q if np.isfinite(sh_wa_q) else sharesbas
                sh_wadil = _flow_val("shareswadil", suf)
                if not np.isfinite(sh_wadil):
                    sh_wadil = sh_wadil_q if np.isfinite(sh_wadil_q) else sh_wa

                ncfo = _flow_val("ncfo", suf)
                ncfi = _flow_val("ncfi", suf)
                ncff = _flow_val("ncff", suf)
                ncf = _flow_val("ncf", suf)
                capex_pos = _flow_val("capex_pos", suf)
                # Sharadar stores capex as NEGATIVE cash outflow!
                capex = -abs(capex_pos) if np.isfinite(capex_pos) else np.nan
                if np.isfinite(ncfo):
                    fcf = ncfo + (capex if np.isfinite(capex) else 0.0)
                else:
                    fcf = np.nan

                sbcomp = _flow_val("sbcomp", suf)
                ncfdiv_pos = _flow_val("ncfdiv_pos", suf)
                ncfdiv = -abs(ncfdiv_pos) if np.isfinite(ncfdiv_pos) else np.nan
                dps = _flow_val("dps", suf)

                # Skip completely empty rows
                if not any(np.isfinite(x) for x in (rev, netinc, bs["assets"], ncfo)):
                    continue

                # 4-quarter balance sheet averages ONLY for T and Y (matches Sharadar!)
                assetsavg = np.nan
                equityavg = np.nan
                invcapavg = np.nan
                if suf in ("T", "Y"):
                    snaps = [_bs_snapshot(q - i) for i in range(4)]
                    a_vals = [s["assets"] for s in snaps if np.isfinite(s["assets"])]
                    e_vals = [s["equity"] for s in snaps if np.isfinite(s["equity"])]
                    ic_vals = [s["invcap"] for s in snaps if np.isfinite(s["invcap"])]
                    if a_vals:
                        assetsavg = float(np.mean(a_vals))
                    if e_vals:
                        equityavg = float(np.mean(e_vals))
                    if ic_vals:
                        invcapavg = float(np.mean(ic_vals))

                marketcap = sharesbas * px if (np.isfinite(sharesbas) and np.isfinite(px)) else np.nan
                ev = (
                    marketcap
                    + (bs["debt"] if np.isfinite(bs["debt"]) else 0.0)
                    - (bs["cashneq"] if np.isfinite(bs["cashneq"]) else 0.0)
                    if np.isfinite(marketcap)
                    else np.nan
                )

                fp_str = f"{q.year}-FY" if suf == "Y" else f"{q.year}-Q{q.quarter}"

                # Precompute concurrent TTM denominators so ARQ/MRQ also carry Sharadar's TTM pe/ps/evebit/evebitda
                rev_ttm = rev if suf in ("T", "Y") else _flow_val("revenue", "T")
                ni_ttm = netinccmn if suf in ("T", "Y") else (
                    _flow_val("netinccmn", "T") if np.isfinite(_flow_val("netinccmn", "T")) else _flow_val("netinc", "T")
                )
                ebit_ttm = ebit if suf in ("T", "Y") else (
                    (_flow_val("netinc", "T") + _flow_val("taxexp", "T") + (_flow_val("intexp", "T") if np.isfinite(_flow_val("intexp", "T")) else 0.0))
                    if (np.isfinite(_flow_val("netinc", "T")) and np.isfinite(_flow_val("taxexp", "T")))
                    else _flow_val("opinc", "T")
                )
                da_ttm = depamor if suf in ("T", "Y") else _flow_val("depamor", "T")
                ebitda_ttm = ebit_ttm + da_ttm if (np.isfinite(ebit_ttm) and np.isfinite(da_ttm)) else ebit_ttm
                eps_ttm = eps if suf in ("T", "Y") else _flow_val("eps", "T")
                dps_ttm = dps if suf in ("T", "Y") else _flow_val("dps", "T")

                rec: dict[str, Any] = {col: np.nan for col in SF1_COLUMNS}
                rec.update(
                    {
                        "ticker": ticker,
                        "dimension": dim,
                        "calendardate": cal_date,
                        "date": row_date,
                        "reportperiod": rep_date,
                        "fiscalperiod": fp_str,
                        "lastupdated": upd_date,
                        # Income statement
                        "revenue": rev,
                        "revenueusd": rev,
                        "cor": cor,
                        "gp": gp,
                        "rnd": rnd,
                        "sgna": sgna,
                        "opex": opex,
                        "opinc": opinc,
                        "intexp": intexp,
                        "taxexp": taxexp,
                        "ebt": ebt,
                        "ebit": ebit,
                        "ebitusd": ebit,
                        "ebitda": ebitda,
                        "ebitdausd": ebitda,
                        "consolinc": consolinc,
                        "netinc": netinc,
                        "netinccmn": netinccmn,
                        "netinccmnusd": netinccmn,
                        "netincdis": netincdis,
                        "netincnci": netincnci,
                        "prefdivis": prefdivis,
                        "eps": eps,
                        "epsdil": epsdil,
                        "epsusd": eps,
                        "dps": dps,
                        "sharesbas": sharesbas,
                        "shareswa": sh_wa,
                        "shareswadil": sh_wadil,
                        "sharefactor": 1.0,
                        "fxusd": 1.0,
                        # Cash flow
                        "ncfo": ncfo,
                        "ncfi": ncfi,
                        "ncff": ncff,
                        "ncf": ncf,
                        "capex": capex,
                        "fcf": fcf,
                        "depamor": depamor,
                        "sbcomp": sbcomp,
                        "ncfdiv": ncfdiv,
                        # Balance sheet
                        "assets": bs["assets"],
                        "assetsavg": assetsavg,
                        "assetsc": bs["assetsc"],
                        "assetsnc": bs["assetsnc"],
                        "cashneq": bs["cashneq"],
                        "cashnequsd": bs["cashneq"],
                        "receivables": bs["receivables"],
                        "inventory": bs["inventory"],
                        "ppnenet": bs["ppnenet"],
                        "intangibles": bs["intangibles"],
                        "tangibles": bs["tangibles"],
                        "liabilities": bs["liabilities"],
                        "liabilitiesc": bs["liabilitiesc"],
                        "liabilitiesnc": bs["liabilitiesnc"],
                        "payables": bs["payables"],
                        "debt": bs["debt"],
                        "debtusd": bs["debt"],
                        "debtc": bs["debtc"],
                        "debtnc": bs["debtnc"],
                        "equity": bs["equity"],
                        "equityavg": equityavg,
                        "equityusd": bs["equity"],
                        "retearn": bs["retearn"],
                        "accoci": bs["accoci"],
                        "deferredrev": bs["deferredrev"],
                        "deposits": bs["deposits"],
                        "invcap": bs["invcap"],
                        "invcapavg": invcapavg,
                        "workingcapital": bs["workingcapital"],
                        # Price & derived ratios
                        "price": px,
                        "marketcap": marketcap,
                        "ev": ev,
                        "grossmargin": _safe_div(gp, rev),
                        "netmargin": _safe_div(netinccmn, rev),
                        "ebitdamargin": _safe_div(ebitda, rev),
                        "ros": _safe_div(ebit, rev),
                        "roa": _safe_div(netinccmn, assetsavg) if suf in ("T", "Y") else np.nan,
                        "roe": _safe_div(netinccmn, equityavg) if suf in ("T", "Y") else np.nan,
                        "roic": _safe_div(ebit, invcapavg) if suf in ("T", "Y") else np.nan,
                        "assetturnover": _safe_div(rev, assetsavg) if suf in ("T", "Y") else np.nan,
                        "currentratio": _safe_div(bs["assetsc"], bs["liabilitiesc"]),
                        "de": _safe_div(bs["liabilities"], bs["equity"]),
                        "bvps": _safe_div(bs["equity"], sh_wa),
                        "tbvps": _safe_div(bs["tangibles"], sh_wa),
                        "fcfps": _safe_div(fcf, sh_wa),
                        "sps": _safe_div(rev, sh_wa),
                        "pe": _safe_div(marketcap, ni_ttm),
                        "pe1": _safe_div(px, eps_ttm),
                        "pb": _safe_div(marketcap, bs["equity"]),
                        "ps": _safe_div(marketcap, rev_ttm),
                        "ps1": _safe_div(px, _safe_div(rev_ttm, sh_wa)),
                        "evebit": _safe_div(ev, ebit_ttm),
                        "evebitda": _safe_div(ev, ebitda_ttm),
                        "payoutratio": _safe_div(dps, eps) if (np.isfinite(dps) and np.isfinite(eps) and eps > 0) else np.nan,
                        "divyield": _safe_div(dps_ttm, px),
                    }
                )
                out_rows.append(rec)

    _build_dim_rows("AR")
    _build_dim_rows("MR")

    if not out_rows:
        return pd.DataFrame(columns=SF1_COLUMNS)
    df = pd.DataFrame(out_rows, columns=SF1_COLUMNS)
    df = df.drop_duplicates(subset=["ticker", "dimension", "date", "reportperiod"], keep="last")
    return df.sort_values(["dimension", "date", "reportperiod"]).reset_index(drop=True)
