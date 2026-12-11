"""
Price/company/earnings data fetching and indicator calculation for
tech_analysis.py. Pulls OHLCV + company names from Yahoo Finance/TWSE and
derives MA/BIAS/KD/MACD/RSI/volume columns.
"""
from __future__ import annotations

import warnings
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from ta.trend import MACD, SMAIndicator

# requests/yfinance transitively trigger urllib3's NotOpenSSLWarning at
# import time; filterwarnings must run before importing them to suppress it,
# which unavoidably breaks import-block contiguity for these two lines only.
warnings.filterwarnings('ignore')
import requests  # pylint: disable=wrong-import-position
import yfinance as yf  # pylint: disable=wrong-import-position

_TWSE_HDR = {'User-Agent': 'Mozilla/5.0', 'Referer': 'https://www.twse.com.tw/'}

_COMPANY_CACHE: dict[str, str] = {}  # symbol → 公司簡稱

_COMPANY_SOURCES = (
    # (url, code field, short-name field) — 上市 (TWSE) then 上櫃 (TPEx)
    ('https://openapi.twse.com.tw/v1/opendata/t187ap03_L', '公司代號', '公司簡稱'),
    ('https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O', 'SecuritiesCompanyCode', 'CompanyAbbreviation'),
)


def _load_company_cache() -> None:
    """Populate _COMPANY_CACHE from TWSE + TPEx OpenAPI (all listed/OTC companies,
    one call each). Each source fails independently."""
    if _COMPANY_CACHE:
        return
    for url, code_key, name_key in _COMPANY_SOURCES:
        try:
            r = requests.get(url, headers=_TWSE_HDR, timeout=10)
            for row in r.json():
                code  = str(row.get(code_key, '')).strip()
                short = str(row.get(name_key, '')).strip()
                if code and short:
                    _COMPANY_CACHE[code] = short
        except Exception:
            pass


def resolve_symbol(arg: str) -> str:
    """Map a CLI argument to a stock code. Codes (ASCII, e.g. 2330/0050) pass
    through unchanged; a company name matches an exact short name first, then a
    unique substring (日月光→3711 日月光投控). Raises ValueError if unknown/ambiguous."""
    arg = arg.strip().upper()
    if arg.isascii():
        return arg
    _load_company_cache()
    exact = [c for c, n in _COMPANY_CACHE.items() if n == arg]
    if exact:
        return exact[0]
    hits = [c for c, n in _COMPANY_CACHE.items() if arg in n]
    if len(hits) == 1:
        return hits[0]
    if hits:
        opts = '、'.join(f'{c} {_COMPANY_CACHE[c]}' for c in hits[:10])
        raise ValueError(f'「{arg}」對應多檔股票，請改用代號：{opts}')
    raise ValueError(f'找不到公司名稱「{arg}」，請改用股票代號')


def fetch_company_name(symbol: str, is_otc: bool = False) -> str:  # pylint: disable=unused-argument
    """Return the Chinese short name for a stock code, or '' if not found.
    is_otc is unused here (the company cache isn't market-specific) but kept
    for call-site symmetry with fetch_institutional(symbol, is_otc=...)."""
    _load_company_cache()
    return _COMPANY_CACHE.get(symbol, '')


def fetch_price_data(symbol: str) -> tuple[pd.DataFrame, str]:
    """400 days of OHLCV for `symbol`, trying .TW then .TWO. Raises if neither has data."""
    end   = datetime.now()
    start = end - timedelta(days=400)  # ~285 trading days, enough for MA200
    for suffix in [".TW", ".TWO"]:
        ticker = f"{symbol}{suffix}"
        # yf.download 的 end 不含當天，加一天才會包含今天的 K 棒
        df = yf.download(ticker, start=start, end=end + timedelta(days=1),
                         progress=False, auto_adjust=False)
        if not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            # Use unadjusted prices (match Taiwan stock app behavior)
            for col in ['Open', 'High', 'Low', 'Close']:
                if col not in df.columns and f'{col}' in df.columns:
                    pass
            return df, ticker
    raise ValueError(f"找不到股票 {symbol} 的數據")


def fetch_stock_earnings_date(ticker: str) -> date | None:
    """Best-effort: this stock's next earnings date via yfinance, or None if unavailable."""
    try:
        cal = yf.Ticker(ticker).calendar
        dates = (cal or {}).get('Earnings Date')
        if not dates:
            return None
        d = dates[0] if isinstance(dates, list) else dates
        return d if isinstance(d, date) else None
    except Exception:
        return None


def _calc_kd(close: pd.Series, high: pd.Series, low: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Taiwan KD: RSV(9) with 1/3 EMA smoothing, initial K=D=50."""
    low9  = low.rolling(9).min()
    high9 = high.rolling(9).max()
    rsv   = ((close - low9) / (high9 - low9) * 100).fillna(50)
    k, d = 50.0, 50.0
    ks, ds = [], []
    for v in rsv:
        k = k * (2/3) + v * (1/3)
        d = d * (2/3) + k * (1/3)
        ks.append(k)
        ds.append(d)
    return pd.Series(ks, index=close.index), pd.Series(ds, index=close.index)


def _calc_rsi(close: pd.Series) -> pd.Series:
    """SMA-based RSI (Cutler's RSI) — matches Taiwan stock app behavior."""
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    return 100 - (100 / (1 + gain / loss))


def calc_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA/BIAS/KD/MACD/RSI/volume columns to `df` in place (and return it)."""
    close = df['Close']
    high  = df['High']
    low   = df['Low']
    vol   = df['Volume']

    for period in [5, 20, 60, 200, 240]:
        df[f'MA{period}'] = (
            SMAIndicator(close, window=period).sma_indicator()
            if len(df) >= period else np.nan
        )

    for period in [5, 20, 60]:
        ma_col = f'MA{period}'
        if not df[ma_col].isna().all():
            df[f'BIAS{period}'] = (close - df[ma_col]) / df[ma_col] * 100

    df['K'], df['D'] = _calc_kd(close, high, low)

    macd_obj = MACD(close, window_slow=26, window_fast=12, window_sign=9)
    df['MACD']        = macd_obj.macd()
    df['MACD_Signal'] = macd_obj.macd_signal()
    df['MACD_Hist']   = macd_obj.macd_diff()

    df['RSI']      = _calc_rsi(close)
    df['Vol_MA20'] = vol.rolling(20).mean()
    df['Ret1']     = close.pct_change()     # daily return

    return df
