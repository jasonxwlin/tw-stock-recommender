"""
Global market sentiment/valuation indicators for tech_analysis.py's regime
overlay: CBOE VIX and the Taiwan Buffett Indicator (market cap / GDP).
"""
from __future__ import annotations

import warnings

import pandas as pd

# requests/yfinance transitively trigger urllib3's NotOpenSSLWarning at
# import time; filterwarnings must run before importing them to suppress it,
# which unavoidably breaks import-block contiguity for these two lines only.
warnings.filterwarnings('ignore')
import requests  # pylint: disable=wrong-import-position
import yfinance as yf  # pylint: disable=wrong-import-position

_TWSE_HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.twse.com.tw/'}


def vix_strategy_state(history: list[tuple[str, float]]) -> tuple[str, str]:
    """Stateful VIX timing rule over (date, close) history, oldest first.

    Buy when VIX reaches 30, buy more at 40+, sell when VIX touches 14 —
    so between triggers the state is 持有中 (with distance to the sell
    line) or 等待 (with distance to the buy line), not just today's zone.
    Market-level signal only; it does not enter the per-stock score.
    """
    holding = False
    bought_more = False
    buy_date = buy_value = sell_date = None
    for date, val in history:
        if not holding and val >= 30:
            holding, bought_more = True, val >= 40
            buy_date, buy_value = date, val
        elif holding and val >= 40:
            bought_more = True
        elif holding and val <= 14:
            holding, sell_date = False, date
    val = history[-1][1]
    if holding and val >= 40:
        return "買入更多", "VIX ≥ 40，市場極度恐慌，依規則買入更多股票"
    if holding and val >= 30:
        return "買入", "VIX ≥ 30，市場恐慌，依規則買入股票"
    if holding:
        extra = "（其間曾觸發買入更多）" if bought_more else ""
        return "持有中", (
            f"{buy_date} VIX {buy_value:.1f} 觸發買入{extra}，"
            f"距賣出線 14 還差 {val - 14:.2f}"
        )
    if val <= 14 and sell_date == history[-1][0]:
        return "賣出", f"VIX 觸及 14（{sell_date}），依規則賣出股票"
    if val <= 14:
        return "等待", "VIX ≤ 14 但目前無持有部位，等待 VIX 回到 30 的買入時機"
    return "等待", f"目前空手，距買入線 30 還差 {30 - val:.2f}，耐心等待"


def fetch_vix() -> dict:
    """Fetch CBOE VIX fear index from Yahoo Finance (2y for strategy state)."""
    try:
        df = yf.download("^VIX", period="2y", progress=False, auto_adjust=True)
        if df.empty:
            return {}
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        val = float(df['Close'].iloc[-1])
        if val < 15:
            level, desc = "極度貪婪", "市場情緒極度樂觀，恐慌指數極低"
        elif val < 20:
            level, desc = "樂觀", "市場情緒良好，波動率偏低"
        elif val < 25:
            level, desc = "中性", "市場波動率適中"
        elif val < 30:
            level, desc = "謹慎", "市場不確定性上升，注意風險"
        elif val < 40:
            level, desc = "恐慌", "市場恐慌情緒，歷史上常現買點"
        else:
            level, desc = "極度恐慌", "市場極度恐慌，可能是逢低布局機會"
        history = [
            (idx.strftime('%Y-%m-%d') if hasattr(idx, 'strftime') else str(idx),
             float(close))
            for idx, close in df['Close'].items() if pd.notna(close)
        ]
        signal, signal_desc = vix_strategy_state(history)
        return {'value': val, 'level': level, 'desc': desc,
                'signal': signal, 'signal_desc': signal_desc}
    except Exception:
        return {}


def _find_market_cap_cell(row: list) -> float | None:
    """Scan a TWSE MI_INDEX row (reversed) for the first plausible 總市值 cell value."""
    for cell in reversed(row):
        try:
            val = float(str(cell).replace(',', ''))
        except ValueError:
            continue
        if val > 1_000_000:  # 億元 level
            return val / 10  # 億 → billion NT$
    return None


def _fetch_twse_market_cap() -> tuple[float | None, str]:
    """Attempt 1: TWSE MI_INDEX market summary. Returns (market_cap_bn, note)."""
    try:
        r = requests.get(
            'https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX',
            params={'response': 'json', 'type': 'MS'},
            headers=_TWSE_HDR,
            timeout=10,
        )
        payload = r.json()
        # TWSE reshaped MI_INDEX: rows now live under tables[].data, the old
        # top-level data[] is empty. Scan both shapes for a 總市值 row.
        rows = list(payload.get('data', []))
        for table in payload.get('tables', []):
            if isinstance(table, dict):
                rows += table.get('data', [])
        for row in rows:
            if not isinstance(row, list):
                continue
            row_text = ' '.join(str(c) for c in row)
            if '總市值' not in row_text and '上市市值' not in row_text:
                continue
            cap = _find_market_cap_cell(row)
            if cap:
                return cap, "TWSE實時"
    except Exception:
        pass
    return None, ""


def _estimate_market_cap_from_twii() -> tuple[float | None, str]:
    """Attempt 2 (fallback): estimate market cap from the ^TWII index value."""
    try:
        twii = yf.download("^TWII", period="5d", progress=False, auto_adjust=True)
        if twii.empty:
            return None, ""
        if isinstance(twii.columns, pd.MultiIndex):
            twii.columns = twii.columns.get_level_values(0)
        idx = float(twii['Close'].iloc[-1])
        # Empirical: TWII ≈ 18000 ↔ market cap ≈ NT$54T → coefficient ≈ 3.0 billion/point
        return idx * 3.0, f"估算(加權指數{idx:.0f}點)"
    except Exception:
        return None, ""


def _classify_buffett_ratio(ratio: float) -> tuple[str, str]:
    if ratio < 80:
        return "嚴重低估", "台股估值極低，長線布局機會"
    if ratio < 120:
        return "合理", "台股估值處於合理區間"
    if ratio < 160:
        return "略偏高", "台股估值略偏高，宜審慎操作"
    if ratio < 200:
        return "偏高", "台股估值偏高，注意風險控管"
    return "高估", "台股估值明顯過高，系統性風險較大"


def fetch_buffett_indicator() -> dict:
    """
    Taiwan Buffett Indicator = 台灣上市市值 / 台灣GDP
    GDP: DGBAS 2025 nominal (NT$ billion); market cap fetched live from TWSE
    or estimated via ^TWII. Update the GDP constant yearly — a stale (2023)
    denominator overstated the ratio by ~22% by late 2026.
    """
    taiwan_gdp_bn = 28_820  # NT$ billion (2025 nominal GDP, DGBAS 行政院主計總處)
    gdp_year      = 2025

    market_cap_bn, note = _fetch_twse_market_cap()
    if market_cap_bn is None:
        market_cap_bn, note = _estimate_market_cap_from_twii()
    if market_cap_bn is None:
        return {}

    ratio = market_cap_bn / taiwan_gdp_bn * 100
    level, desc = _classify_buffett_ratio(ratio)

    return {
        'ratio':         ratio,
        'market_cap_bn': market_cap_bn,
        'gdp_bn':        taiwan_gdp_bn,
        'gdp_year':      gdp_year,
        'level':         level,
        'desc':          desc,
        'note':          note,
    }
