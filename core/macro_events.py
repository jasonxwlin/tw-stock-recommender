"""
Macro-event calendar for tech_analysis.py's warning banner: upcoming
FOMC / PCE / GDP / CPI / PPI / NFP release dates. Informational only —
never affects scoring.
"""
from __future__ import annotations

import os
import re
import warnings
from datetime import date, datetime, timedelta

# requests transitively triggers urllib3's NotOpenSSLWarning at import time;
# filterwarnings must run before importing it to suppress it.
warnings.filterwarnings('ignore')
import requests  # pylint: disable=wrong-import-position


# ─────────────────────────────────────────────────────────────────────────────
# Macro event calendar — FOMC / PCE / GDP / CPI / PPI / NFP, informational only
# (no score impact)
# ─────────────────────────────────────────────────────────────────────────────
# ponytail: FOMC/PCE/GDP are scraped from official government calendar pages
# (stable table/markup, no ToS issue). CPI/PPI/NFP come from the ForexFactory
# weekly calendar JSON (no API key needed) because bls.gov blocks datacenter
# IPs (403) and FRED needs a key; FRED stays as an optional extra source when
# FRED_API_KEY is set. Every source fails silently on its own — one source
# breaking (page redesign, network hiccup) never blocks the others.

_UA = {"User-Agent": "Mozilla/5.0"}


def _parse_month_day(month_day: str, year: int) -> date | None:
    try:
        return datetime.strptime(f"{month_day.strip()} {year}", "%B %d %Y").date()
    except ValueError:
        return None


def _parse_fomc_events(html: str, today: date, horizon: date) -> list[dict]:
    events = []
    for year_str, block in re.findall(r'(\d{4}) FOMC Meetings</a></h4>(.*?)(?=<h4>|\Z)', html, re.S):
        year   = int(year_str)
        months = re.findall(r'fomc-meeting__month[^"]*"><strong>(\w+)</strong>', block)
        dates  = re.findall(r'fomc-meeting__date[^"]*">([^<]+)<', block)
        for month, day_range in zip(months, dates):
            last_day = re.sub(r'\*', '', day_range).split('-')[-1].strip()
            d = _parse_month_day(f"{month} {last_day}", year)
            if d and today <= d <= horizon:
                events.append({'date': d, 'name': 'FOMC利率決策會議'})
    return events


def _parse_bea_events(html: str, today: date, horizon: date) -> list[dict]:
    """BEA release schedule covers both PCE ('Personal Income and Outlays') and
    quarterly GDP estimates (titles starting 'GDP (...)' — excludes the unrelated
    'GDP by County' regional release, which isn't market-moving)."""
    events = []
    year_m = re.search(r'Year (\d{4})', html)
    year   = int(year_m.group(1)) if year_m else today.year
    for row in re.findall(r'<tr class="scheduled-releases-type-press">(.*?)</tr>', html, re.S):
        date_m  = re.search(r'release-date">([^<]+)<', row)
        title_m = re.search(r'release-title[^>]*>([^<]+)', row)
        if not date_m or not title_m:
            continue
        title = title_m.group(1).strip()
        if 'Personal Income and Outlays' in title:
            name = '美國PCE物價指數公布'
        elif title.startswith('GDP ('):
            name = '美國GDP公布'
        else:
            continue
        d = _parse_month_day(date_m.group(1), year)
        if d and today <= d <= horizon:
            events.append({'date': d, 'name': name})
    return events


# ForexFactory weekly calendar titles → banner labels. Exact-title match only:
# 'Core PPI m/m' / 'Core CPI m/m' share the same release slot as the headline
# print, so matching them too would double-list one event.
_FF_EVENT_NAMES = {
    'PPI m/m': '美國PPI公布',
    'CPI m/m': '美國CPI公布',
    'Non-Farm Employment Change': '美國非農就業報告(NFP)',
}


def _parse_ff_events(data, today: date, horizon: date) -> list[dict]:
    """CPI/PPI/NFP release dates from the ForexFactory calendar JSON.

    This is the no-API-key path: bls.gov 403s datacenter IPs and FRED needs a
    key, so without this feed CPI/PPI/NFP never reach the banner in cloud runs.
    """
    events = []
    if not isinstance(data, list):
        return events
    for item in data:
        if not isinstance(item, dict) or item.get('country') != 'USD':
            continue
        name = _FF_EVENT_NAMES.get(item.get('title'))
        if not name:
            continue
        try:
            d = datetime.fromisoformat(str(item.get('date'))).date()
        except ValueError:
            continue
        if today <= d <= horizon:
            events.append({'date': d, 'name': name})
    return events


def fetch_macro_events(days_ahead: int = 7) -> list[dict]:
    """Best-effort scrape of upcoming macro events within `days_ahead` days.
    Each source fails silently and independently — a missing FRED_API_KEY
    just means the FRED cross-check is skipped (CPI/PPI/NFP still come from
    the ForexFactory feed), a federalreserve.gov redesign just means FOMC
    is skipped, etc.
    """
    today   = date.today()
    horizon = today + timedelta(days=days_ahead)
    events: list[dict] = []

    try:
        html = requests.get(
            "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
            headers=_UA, timeout=10,
        ).text
        events += _parse_fomc_events(html, today, horizon)
    except Exception:
        pass

    try:
        html = requests.get("https://www.bea.gov/news/schedule", headers=_UA, timeout=10).text
        events += _parse_bea_events(html, today, horizon)
    except Exception:
        pass

    # CPI/PPI/NFP without an API key. The feed is one calendar week per file,
    # so a 7-day horizon starting late in the week needs next week's file too
    # (which 404s until it is published — that failure is expected and silent).
    for feed in ("ff_calendar_thisweek.json", "ff_calendar_nextweek.json"):
        try:
            data = requests.get(
                f"https://nfs.faireconomy.media/{feed}", headers=_UA, timeout=10,
            ).json()
            events += _parse_ff_events(data, today, horizon)
        except Exception:
            pass

    api_key = os.environ.get('FRED_API_KEY')
    if api_key:
        for release_id, name in [(10, '美國CPI公布'), (46, '美國PPI公布'),
                                 (50, '美國非農就業報告(NFP)')]:
            try:
                resp = requests.get(
                    "https://api.stlouisfed.org/fred/release/dates",
                    params={
                        'release_id': release_id,
                        'api_key': api_key,
                        'file_type': 'json',
                        'realtime_start': today.isoformat(),
                        'realtime_end': horizon.isoformat(),
                        # Upcoming releases have no data yet by definition —
                        # 'false' here silently strips every future date.
                        'include_release_dates_with_no_data': 'true',
                    },
                    timeout=10,
                ).json()
                for rd in resp.get('release_dates', []):
                    d = datetime.strptime(rd['date'], '%Y-%m-%d').date()
                    if today <= d <= horizon:
                        events.append({'date': d, 'name': name})
            except Exception:
                pass

    # The same release can arrive from two sources (ForexFactory + FRED).
    unique = {(e['date'], e['name']): e for e in events}
    return sorted(unique.values(), key=lambda e: e['date'])
