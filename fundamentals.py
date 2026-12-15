#!/usr/bin/env python3
"""
Taiwan Stock Fundamental Snapshot — reference only, no scoring.
Valuation percentile (P/E, P/B vs trailing 12mo), monthly revenue YoY trend,
and quarterly profitability trend (ROE, gross margin). Does not feed into
tech_analysis.py's recommendation — purely informational.
"""
from __future__ import annotations
import json
import re
import sys
import warnings
from datetime import date
from pathlib import Path

# requests/yfinance (and tech_analysis, which imports them too) transitively
# trigger urllib3's NotOpenSSLWarning at import time; filterwarnings must run
# before importing any of them to suppress it, which unavoidably breaks
# import-block contiguity for these lines only.
warnings.filterwarnings('ignore')
import requests  # pylint: disable=wrong-import-position
import yfinance as yf  # pylint: disable=wrong-import-position

from tech_analysis import (  # pylint: disable=wrong-import-position
    DISCLAIMER, fetch_company_name, fetch_price_data, print_cli_error, resolve_symbol,
)

_VALUATION_CACHE_FILE = Path(__file__).parent / "data" / "valuation_cache.json"
_REVENUE_CACHE_FILE   = Path(__file__).parent / "data" / "revenue_cache.json"
_TWSE_HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.twse.com.tw/'}
_TPEX_HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.tpex.org.tw/'}
_MOPS_HDR = {'User-Agent': 'Mozilla/5.0'}


def _roc_year(d: date) -> int:
    return d.year - 1911


def _months_back(n: int) -> list[date]:
    """First-of-month dates for the past n months, newest first."""
    out = []
    y, m = date.today().year, date.today().month
    for _ in range(n):
        out.append(date(y, m, 1))
        m -= 1
        if m == 0:
            m, y = 12, y - 1
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Valuation percentile — P/E, P/B vs trailing 12mo history
# ─────────────────────────────────────────────────────────────────────────────
# ponytail: TWSE gives a whole month per request (one call/month); TPEx has no
# such per-stock-per-month endpoint, only whole-market-per-day, so we sample
# one day per month instead. Both fail silently and independently per month.
#
# Past months never change once published, so they're cached to disk forever
# (same pattern as tech_analysis.py's taifex_net_pos_cache.json) — a fresh run
# across N stocks only needs ~N fresh requests (this month) instead of ~12N,
# which is what was tripping TWSE's anti-flood protection (HTTP 428).

def _load_json(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_json(path: Path, obj: dict) -> None:
    try:
        path.write_text(json.dumps(obj, ensure_ascii=False, indent=0))
    except OSError:
        pass


def _load_valuation_cache() -> dict:
    return _load_json(_VALUATION_CACHE_FILE)


def _save_valuation_cache(cache: dict) -> None:
    _save_json(_VALUATION_CACHE_FILE, cache)


def _fetch_pe_pb_twse_month(symbol: str, first_of_month: date) -> list[dict]:
    try:
        r = requests.get(
            "https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU",
            params={'date': first_of_month.strftime('%Y%m01'), 'stockNo': symbol, 'response': 'json'},
            headers=_TWSE_HDR, timeout=10,
        ).json()
    except Exception:
        return []
    rows = []
    for row in r.get('data', []):
        try:
            rows.append({'pe': float(row[3]), 'pb': float(row[4])})
        except (ValueError, IndexError):
            continue
    return rows


def _fetch_pe_pb_tpex_day(symbol: str, day: date) -> dict | None:
    date_str = f"{_roc_year(day)}/{day.month:02d}/{day.day:02d}"
    try:
        r = requests.get(
            "https://www.tpex.org.tw/web/stock/aftertrading/peratio_analysis/pera_result.php",
            params={'l': 'zh-tw', 'd': date_str, 'o': 'json'},
            headers=_TPEX_HDR, timeout=10,
        ).json()
        rows = r.get('tables', [{}])[0].get('data', [])
    except Exception:
        return None
    for row in rows:
        if row[0] == symbol:
            try:
                return {'pe': float(row[2]), 'pb': float(row[6])}
            except (ValueError, IndexError):
                return None
    return None


# Official OpenAPI snapshots: ONE request returns every listed (TWSE) / OTC (TPEx)
# stock's latest P/E, P/B and dividend yield, with its date — no per-stock calls,
# so a multi-stock run can't trip TWSE's anti-flood (HTTP 428) the way the
# per-month BWIBBU queries below do (2382/2449 often came back empty, and others
# silently fell back to months-old cached values).
_OPENAPI_PE = {
    False: ("https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL",
            'Code', 'PEratio', 'PBratio', 'DividendYield'),
    True:  ("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis",
            'SecuritiesCompanyCode', 'PriceEarningRatio', 'PriceBookRatio', 'YieldRatio'),
}
_OPENAPI_PE_CACHE: dict[bool, dict[str, dict]] = {}  # is_otc → {code: row}, fetched once per process


def _num(v) -> float | None:
    try:
        return float(str(v).replace(',', ''))
    except (TypeError, ValueError):
        return None


def _roc_date_to_iso(s: str) -> str | None:
    """'1151117' (ROC yyyMMdd) → '2026-11-17'."""
    s = str(s).strip()
    if len(s) != 7 or not s.isdigit():
        return None
    return f"{int(s[:3]) + 1911}-{s[3:5]}-{s[5:]}"


def _fetch_pe_pb_openapi(symbol: str, is_otc: bool) -> dict | None:
    if is_otc not in _OPENAPI_PE_CACHE:
        url, code_k, pe_k, pb_k, dy_k = _OPENAPI_PE[is_otc]
        table: dict[str, dict] = {}
        try:
            for row in requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=15).json():
                pe, pb = _num(row.get(pe_k)), _num(row.get(pb_k))
                if pe is None and pb is None:
                    continue
                table[str(row.get(code_k, '')).strip()] = {
                    'pe': pe, 'pb': pb, 'dy': _num(row.get(dy_k)),
                    'as_of': _roc_date_to_iso(row.get('Date', '')), 'stale': False,
                }
        except Exception:
            pass
        _OPENAPI_PE_CACHE[is_otc] = table
    return _OPENAPI_PE_CACHE[is_otc].get(symbol)


def fetch_valuation_snapshot(symbol: str, is_otc: bool, months: int = 12) -> dict:
    """Best-effort current P/E, P/B, dividend yield. Official OpenAPI snapshot first;
    if that's unavailable, fall back to the per-month BWIBBU history, marked stale
    with the month the value is from."""
    return _fetch_pe_pb_openapi(symbol, is_otc) or _valuation_from_monthly_history(symbol, is_otc, months)


def _valuation_from_monthly_history(symbol: str, is_otc: bool, months: int = 12) -> dict:
    """Fallback: current P/E, P/B only (no percentile — a partially-filled
    cache would make it misleading). Trailing `months` of history still builds
    up in the cache in the background: one new past month is fetched per call,
    plus the current month (always refreshed since it's still accumulating).
    Full history fills in gradually over ~`months` repeated invocations,
    staying well under TWSE's anti-flood threshold either way."""
    cache = _load_valuation_cache()
    stock_cache = cache.setdefault(symbol, {})
    current_ym = date.today().strftime('%Y-%m')
    dirty = False
    fetched_new_past_month = False

    def _fetch(d: date) -> list[dict]:
        if is_otc:
            row = _fetch_pe_pb_tpex_day(symbol, d.replace(day=5))
            return [row] if row else []
        return _fetch_pe_pb_twse_month(symbol, d)

    last, last_ym = None, None   # newest row seen, and the month it came from
    for d in reversed(_months_back(months)):
        ym = d.strftime('%Y-%m')
        if ym == current_ym:
            rows = _fetch(d)
        elif ym in stock_cache:
            rows = stock_cache[ym]
        elif not fetched_new_past_month:
            rows = _fetch(d)
            fetched_new_past_month = True
            if rows:
                stock_cache[ym] = rows
                dirty = True
        else:
            rows = []
        if rows:
            last, last_ym = rows[-1], ym

    if dirty:
        _save_valuation_cache(cache)
    if last is None:
        return {}
    return {'pe': last['pe'], 'pb': last.get('pb'), 'as_of': last_ym, 'stale': last_ym != current_ym}


# ─────────────────────────────────────────────────────────────────────────────
# Monthly revenue YoY trend — MOPS historical monthly revenue report
# ─────────────────────────────────────────────────────────────────────────────

_REV_ROW_RE = re.compile(
    r'<tr align=right><td align=center>(\d+)</td>'
    r'<td align=left>([^<]*)</td>'
    r'<td nowrap>\s*([\-\d,]+)</td>'
    r'<td nowrap>\s*([\-\d,]+)</td>'
    r'<td nowrap>\s*([\-\d,]+)</td>'
    r'<td nowrap>\s*([\-\d.]+)</td>'
    r'<td nowrap>\s*([\-\d.]+)</td>',
    re.I,
)


def _parse_revenue_table(html: str) -> dict[str, float]:
    """{symbol: YoY %} for every company on one MOPS monthly page."""
    out = {}
    for m in _REV_ROW_RE.finditer(html):
        try:
            out[m.group(1)] = float(m.group(7))
        except ValueError:
            pass
    return out


def _parse_revenue_yoy(html: str, symbol: str) -> float | None:
    return _parse_revenue_table(html).get(symbol)


# ponytail: each MOPS page is the whole market for one month, and a published
# month never changes — so it's parsed once and cached to disk (gitignored,
# ~20KB/month). Re-downloading it per stock (6 months × N stocks) got the IP
# refused by MOPS (SSL handshake failure) and silently emptied the YoY column.
_REVENUE_CACHE: dict | None = None
_REVENUE_FAILED: set[str] = set()
_REVENUE_CACHE_RUN: dict[str, dict[str, float]] = {}


def _revenue_month_final(d: date) -> bool:
    """Companies file monthly revenue by the 10th of the next month, so a
    month's page is complete (safe to cache forever) from the 15th onward."""
    y, m = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return date.today() >= date(y, m, 15)


def _revenue_month(market: str, d: date) -> dict[str, float]:
    global _REVENUE_CACHE  # pylint: disable=global-statement
    if _REVENUE_CACHE is None:
        _REVENUE_CACHE = _load_json(_REVENUE_CACHE_FILE)
    key = f"{market}/{d.year}-{d.month:02d}"
    if key in _REVENUE_CACHE:
        return _REVENUE_CACHE[key]
    if key in _REVENUE_CACHE_RUN:
        return _REVENUE_CACHE_RUN[key]
    if key in _REVENUE_FAILED:   # already failed this run — don't hammer MOPS per stock
        return {}
    url = f"https://mopsov.twse.com.tw/nas/t21/{market}/t21sc03_{_roc_year(d)}_{d.month}_0.html"
    try:
        html = requests.get(url, headers=_MOPS_HDR, timeout=10).content.decode('big5', errors='ignore')
    except Exception:
        html = ''
    table = _parse_revenue_table(html)
    if not table:  # refused / not published yet → retried on the next run
        _REVENUE_FAILED.add(key)
    elif _revenue_month_final(d):
        _REVENUE_CACHE[key] = table
        _save_json(_REVENUE_CACHE_FILE, _REVENUE_CACHE)
    else:  # still filling in (filing deadline is the 10th) — this run only
        _REVENUE_CACHE_RUN[key] = table
    return table


def fetch_monthly_revenue(symbol: str, is_otc: bool, months: int = 6) -> list[dict]:
    """Best-effort: trailing `months` of YoY revenue growth, oldest first.
    Skips the current calendar month — MOPS publishes ~10 days after month end,
    so this month's figure usually isn't out yet."""
    market = 'otc' if is_otc else 'sii'
    out = []
    for d in reversed(_months_back(months + 1)[1:]):
        yoy = _revenue_month(market, d).get(symbol)
        if yoy is not None:
            out.append({'year_month': f"{d.year}/{d.month:02d}", 'yoy_pct': yoy})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Quarterly profitability trend — ROE, gross margin (yfinance)
# ─────────────────────────────────────────────────────────────────────────────

def fetch_quality_trend(ticker: str, quarters: int = 4) -> list[dict]:
    """Best-effort: trailing `quarters` of single-quarter ROE and gross margin.
    ROE here is quarterly net income / quarter-end equity (not annualized) —
    a trend indicator across quarters, not comparable to headline annual ROE."""
    try:
        t = yf.Ticker(ticker)
        qf, qbs = t.quarterly_financials, t.quarterly_balance_sheet
        if qf is None or qf.empty or qbs is None or qbs.empty:
            return []
        equity_row = 'Common Stock Equity' if 'Common Stock Equity' in qbs.index else 'Stockholders Equity'
        # Yahoo renamed the revenue row: TW tickers now report 'Operating
        # Revenue' with no 'Total Revenue' row, which silently N/A'd every
        # gross margin. Accept either name.
        revenue_row = next(
            (r for r in ('Total Revenue', 'Operating Revenue') if r in qf.index), None)
        out = []
        for col in qf.columns[:quarters]:
            revenue = qf.at[revenue_row, col] if revenue_row else None
            gross   = qf.at['Gross Profit', col] if 'Gross Profit' in qf.index else None
            net     = qf.at['Net Income', col] if 'Net Income' in qf.index else None
            equity  = qbs.at[equity_row, col] if col in qbs.columns and equity_row in qbs.index else None
            out.append({
                'quarter': col.date().isoformat(),
                'gross_margin': (gross / revenue * 100) if gross and revenue else None,
                'roe': (net / equity * 100) if net and equity else None,
            })
        return list(reversed(out))
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# Combine + report
# ─────────────────────────────────────────────────────────────────────────────

def analyze_fundamentals(symbol: str, is_otc: bool, ticker: str) -> dict:
    """Combine valuation/revenue/quality snapshots — reference only, no score."""
    return {
        'valuation': fetch_valuation_snapshot(symbol, is_otc),
        'revenue':   fetch_monthly_revenue(symbol, is_otc),
        'quality':   fetch_quality_trend(ticker),
    }


def fmt_report(symbol: str, company_name: str, r: dict) -> str:
    """Render analyze_fundamentals()'s result dict into the text snapshot report."""
    W = 70
    lines: list[str] = []
    lines.append("=" * W)
    name_str = f"  {company_name}" if company_name else ""
    lines.append(f"  股票代號: {symbol}{name_str}  [基本面快照 - 僅供參考，不計分]")

    lines.append("-" * W)
    val = r.get('valuation') or {}
    if val:
        as_of = val.get('as_of')
        if val.get('stale'):
            lines.append(f"  估值: ⚠ 即時資料取得失敗，以下為 {as_of} 的舊資料")
        else:
            lines.append(f"  估值:{f'（資料日期 {as_of}）' if as_of else ''}")
        lines.append(f"    本益比: {val['pe']:.2f}" if val.get('pe') is not None else "    本益比: N/A（虧損或無資料）")
        if val.get('pb') is not None:
            lines.append(f"    股價淨值比: {val['pb']:.2f}")
        if val.get('dy') is not None:
            lines.append(f"    殖利率: {val['dy']:.2f}%")
    else:
        lines.append("  估值: 資料無法取得")

    lines.append("-" * W)
    rev = r.get('revenue') or []
    if rev:
        lines.append("  月營收年增率趨勢:")
        for item in rev:
            lines.append(f"    {item['year_month']}: {item['yoy_pct']:+.2f}%")
    else:
        lines.append("  月營收趨勢: 資料無法取得")

    lines.append("-" * W)
    qual = r.get('quality') or []
    if qual:
        lines.append("  獲利能力趨勢（近四季，單季數字）:")
        for item in qual:
            roe_str = f"{item['roe']:.1f}%" if item['roe'] is not None else "N/A"
            gm_str  = f"{item['gross_margin']:.1f}%" if item['gross_margin'] is not None else "N/A"
            lines.append(f"    {item['quarter']}: 單季ROE={roe_str}  毛利率={gm_str}")
    else:
        lines.append("  獲利能力趨勢: 資料無法取得")

    lines.append("=" * W)
    return "\n".join(lines)


def main():
    """CLI entry point: print a fundamentals snapshot for each symbol in sys.argv."""
    if len(sys.argv) < 2:
        print("用法: python3 fundamentals.py <代號或公司名稱1> [代號或公司名稱2] ...")
        print("範例: python3 fundamentals.py 2330 2317  或  python3 fundamentals.py 台積電")
        sys.exit(1)

    for sym in sys.argv[1:]:
        try:
            sym = resolve_symbol(sym)
            print(f"\n正在抓取 {sym} 基本面數據...")
            _, ticker = fetch_price_data(sym)
            is_otc = ticker.endswith('.TWO')
            company_name = fetch_company_name(sym, is_otc=is_otc)
            result = analyze_fundamentals(sym, is_otc, ticker)
            print(fmt_report(sym, company_name, result))
        except Exception as e:
            print_cli_error(sym, e)
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
