"""
ponytail: minimal runnable check for fetch_futures_sentiment()'s bucketing/scoring
math (the non-trivial branch/loop logic added for the TXF futures overlay,
covering both the net-position and gross-short-OI signals).
No network calls — TWII prices and the on-disk cache are both faked.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from unittest import mock

import numpy as np
import pandas as pd

import tech_analysis as ta


def _fake_twii(n=60):
    dates = pd.bdate_range("2026-01-01", periods=n)
    # steady uptrend so forward-5d returns are mostly positive/known, not flat/NaN
    close = pd.Series(np.linspace(100, 160, n), index=dates)
    df = pd.DataFrame({"Close": close})
    return df


def test_insufficient_samples_scores_zero(tmp_path):
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii()
    today = twii.index[-1].strftime("%Y/%m/%d")
    cache_file.write_text(json.dumps({today: {"net": -1000.0, "short": 90000.0}}))  # 1 sample

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(None, None)):  # backfill misses
        result = ta.fetch_futures_sentiment()

    assert result["bonus"] == 0.0
    assert result["short_bonus"] == 0.0
    assert "門檻" in result["note"] or "僅" in result["note"]
    assert "僅" in result["short_note"]


def test_deep_short_bucket_scores_nonzero_with_enough_samples(tmp_path):
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii(n=60)
    # fetch_futures_sentiment looks up "today" = the LAST row of the fetched TWII
    # series, so the cache must include that exact date to avoid a live network call.
    dates = twii.index[-20:]

    # Build 20 cached days cycling through 5 levels for both fields so today's
    # value (the last day, which itself gets dropped from `known` for lacking a
    # forward 5d outcome) still falls inside the range the quartiles were fit on.
    cache = {}
    for i, d in enumerate(dates):
        cache[d.strftime("%Y/%m/%d")] = {
            "net":   -50000.0 + (i % 5) * 8000.0,   # cycles -50k..-18k
            "short":  90000.0 + (i % 5) * 3000.0,   # cycles 90k..102k
        }
    cache_file.write_text(json.dumps(cache))

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii):
        result = ta.fetch_futures_sentiment()

    assert result["sample_n"] == 20
    assert result["bucket"] is not None
    assert result["bucket_n"] >= 3
    assert isinstance(result["bonus"], float)
    assert abs(result["bonus"]) <= 0.5  # dampened range (halved, |excess|<=1)

    assert result["short_bucket"] is not None
    assert isinstance(result["short_bonus"], float)
    assert abs(result["short_bonus"]) <= 0.5


def test_legacy_float_cache_entries_still_work(tmp_path):
    """Cache files written before the short-OI field existed used a plain float."""
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii(n=60)
    dates = twii.index[-20:]
    cache = {d.strftime("%Y/%m/%d"): -50000.0 + (i % 5) * 8000.0 for i, d in enumerate(dates)}
    cache_file.write_text(json.dumps(cache))

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(None, None)):
        result = ta.fetch_futures_sentiment()

    # legacy entry for "today" isn't a dict, so it's treated as missing and the
    # (mocked) live fetch is attempted and returns nothing — graceful, no crash.
    assert result["net_pos"] is None
    assert result["bonus"] == 0.0


def test_backfills_recent_missing_days(tmp_path):
    """Days the cron missed (machine asleep / rate-limited) get fetched on the next run."""
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii()
    today = twii.index[-1].strftime("%Y/%m/%d")
    cache_file.write_text(json.dumps({today: {"net": -1000.0, "short": 90000.0}}))

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(-2000.0, 91000.0)) as m:
        ta.fetch_futures_sentiment()

    cached = json.loads(cache_file.read_text())
    assert m.call_count == ta.FUTURES_BACKFILL_DAYS  # today already cached → only past days fetched
    for d in twii.index[-1 - ta.FUTURES_BACKFILL_DAYS:-1]:
        assert cached[d.strftime("%Y/%m/%d")] == {"net": -2000.0, "short": 91000.0}


def test_blocked_fetch_degrades_gracefully(tmp_path):
    cache_file = tmp_path / "cache.json"
    cache_file.write_text("{}")
    twii = _fake_twii()

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(None, None)):
        result = ta.fetch_futures_sentiment()

    assert result["net_pos"] is None
    assert result["short_oi"] is None
    assert result["bonus"] == 0.0
    assert result["short_bonus"] == 0.0
    assert not cache_file.exists() or json.loads(cache_file.read_text()) == {}


def test_intraday_run_falls_back_to_previous_trading_day(tmp_path):
    """Noon runs: today's TAIFEX futures aren't published until ~15:00, so
    today's entry is missing — use the most recent available day, labelled."""
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii(n=60)
    dates = twii.index[-20:-1]  # up to yesterday; today deliberately absent
    cache = {}
    for i, d in enumerate(dates):
        cache[d.strftime("%Y/%m/%d")] = {
            "net":   -50000.0 + (i % 5) * 8000.0,
            "short":  90000.0 + (i % 5) * 3000.0,
        }
    cache_file.write_text(json.dumps(cache))

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(None, None)):
        result = ta.fetch_futures_sentiment()

    yesterday = twii.index[-2].strftime("%Y/%m/%d")
    assert result["as_of"] == yesterday
    assert result["net_pos"] == cache[yesterday]["net"]
    assert result["short_oi"] == cache[yesterday]["short"]


def test_fallback_scans_cache_not_twii_bar_dates(tmp_path):
    """Yahoo ^TWII sometimes skips a trading day (2026-12-15 missing at the
    12/16 noon run); the fallback must still find the cached entry for the
    skipped day instead of jumping to the day before it."""
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii(n=60)
    skipped = twii.index[-2]  # yesterday: cached, but no TWII bar
    twii = twii.drop(index=skipped)
    cache = {}
    for i, d in enumerate(twii.index[-20:-1]):
        cache[d.strftime("%Y/%m/%d")] = {
            "net":   -50000.0 + (i % 5) * 8000.0,
            "short":  90000.0 + (i % 5) * 3000.0,
        }
    cache[skipped.strftime("%Y/%m/%d")] = {"net": -93429.0, "short": 106986.0}
    cache_file.write_text(json.dumps(cache))

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta, "fetch_futures_net_position", return_value=(None, None)):
        result = ta.fetch_futures_sentiment()

    assert result["as_of"] == skipped.strftime("%Y/%m/%d")
    assert result["net_pos"] == -93429.0


def test_backfill_attempts_day_missing_from_twii_bars(tmp_path):
    """Backfill must key off calendar weekdays, not TWII bar dates: if Yahoo
    skips yesterday's bar and yesterday isn't cached yet, the old index-keyed
    backfill never attempted it (2026-12-18 noon report stayed on 12/16
    futures data while 12/17 was already published). The newest missing day
    also gets one retry against a transient TAIFEX/Cloudflare block."""
    cache_file = tmp_path / "cache.json"
    twii = _fake_twii(n=60)
    yesterday = twii.index[-2]
    twii = twii.drop(index=yesterday)  # yesterday: no TWII bar, not cached
    cache = {}
    for i, d in enumerate(twii.index[-20:-1]):
        cache[d.strftime("%Y/%m/%d")] = {
            "net":   -50000.0 + (i % 5) * 8000.0,
            "short":  90000.0 + (i % 5) * 3000.0,
        }
    cache_file.write_text(json.dumps(cache))

    yesterday_str = yesterday.strftime("%Y/%m/%d")
    attempts = {"n": 0}

    def flaky_fetch(date_str):
        if date_str != yesterday_str:
            return None, None
        attempts["n"] += 1
        if attempts["n"] == 1:
            return None, None  # transient block
        return -101935.0, 108000.0

    with mock.patch.object(ta, "FUTURES_CACHE_FILE", cache_file), \
         mock.patch("yfinance.download", return_value=twii), \
         mock.patch.object(ta.time, "sleep", return_value=None), \
         mock.patch.object(ta, "fetch_futures_net_position", side_effect=flaky_fetch):
        result = ta.fetch_futures_sentiment()

    assert attempts["n"] == 2
    assert result["as_of"] == yesterday_str
    assert result["net_pos"] == -101935.0
