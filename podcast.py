#!/usr/bin/env python3
"""
股癌 (Gooaye) podcast snapshot — reference only, no scoring.
Lists the latest episodes from the official RSS feed (SoundOn). Show notes are
just a one-line tagline plus sponsor copy, so the actual views come from
community notes (vocus 癌粉 publishes a transcript + 重點整理 the same day);
the stock-analysis workflow (AGENTS.md) searches for and summarizes those.
Does not feed into tech_analysis.py.
"""
from __future__ import annotations
import re
import sys
import warnings
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

warnings.filterwarnings('ignore')
import requests  # pylint: disable=wrong-import-position

from tech_analysis import DISCLAIMER  # pylint: disable=wrong-import-position

FEED_URL = "https://feeds.soundon.fm/podcasts/954689a5-3096-43a4-a80b-7810b219cef3.xml"
_UA = {"User-Agent": "Mozilla/5.0"}


def _parse_feed(xml: bytes, limit: int) -> list[dict]:
    """Newest-first episodes: {'ep', 'title', 'date', 'tagline', 'link'}.
    Titles look like 「EP721 | 🌵」; the tagline is the first line of the notes."""
    out = []
    for item in ET.fromstring(xml).iter('item'):
        title = (item.findtext('title') or '').strip()
        ep_m  = re.match(r'EP\s*(\d+)', title)
        try:
            pub = parsedate_to_datetime(item.findtext('pubDate') or '').date()
        except (TypeError, ValueError):
            continue
        notes = re.sub(r'<[^>]+>', '\n', item.findtext('description') or '')
        tagline = next((ln.strip() for ln in notes.splitlines() if ln.strip()), '')
        out.append({
            'ep': int(ep_m.group(1)) if ep_m else None,
            'title': title,
            'date': pub,
            'tagline': tagline[:60],
            'link': (item.findtext('link') or '').strip() or None,
        })
        if len(out) >= limit:
            break
    return out


def fetch_latest_episodes(limit: int = 2) -> list[dict]:
    """Best-effort: latest `limit` episodes, [] on any failure."""
    try:
        r = requests.get(FEED_URL, headers=_UA, timeout=15)
        r.raise_for_status()
        return _parse_feed(r.content, limit)
    except Exception:
        return []


def fmt_report(episodes: list[dict]) -> str:
    """Render the episode list plus the search phrase for community notes."""
    W = 70
    lines = ["=" * W, "  股癌 Gooaye 最新集數 [podcast 快照 - 僅供參考，不評分]", "-" * W]
    if not episodes:
        lines.append("  資料無法取得")
    for e in episodes:
        lines.append(f"  {e['date']}  {e['title']}  — {e['tagline']}")
        if e.get('link'):
            lines.append(f"      {e['link']}")
        if e.get('ep'):
            lines.append(f"      重點整理搜尋: 股癌 EP{e['ep']} 重點")
    lines.append("=" * W)
    return "\n".join(lines)


def main():
    """CLI entry point: print the latest 股癌 episodes."""
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    print(fmt_report(fetch_latest_episodes(limit)))
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
