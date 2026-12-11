#!/usr/bin/env python3
"""Self-check for podcast.py — feed parsing, fetch failure, report, main().
No real network calls — requests is mocked at the boundary."""
from __future__ import annotations
import sys
from datetime import date
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest import mock

import podcast as p

FEED = """<?xml version="1.0"?><rss><channel>
<item><title>EP721 | 🌵</title><link>https://example.com/721</link>
<pubDate>Wed, 09 Dec 2026 07:40:50 GMT</pubDate>
<description><![CDATA[<p>爸，我看看就好</p><p>📈 業配文字</p>]]></description></item>
<item><title>EP720 | 🌰</title><pubDate>Sat, 05 Dec 2026 07:00:00 GMT</pubDate>
<description>我認得這些渣男</description></item>
<item><title>特別篇</title><pubDate>not a date</pubDate></item>
<item><title>EP719 | x</title><pubDate>Wed, 02 Dec 2026 07:00:00 GMT</pubDate></item>
</channel></rss>""".encode()


def test_parse_feed_newest_first_with_ep_number_and_tagline():
    eps = p._parse_feed(FEED, limit=2)
    assert [e['ep'] for e in eps] == [721, 720]
    assert eps[0] == {'ep': 721, 'title': 'EP721 | 🌵', 'date': date(2026, 12, 9),
                      'tagline': '爸，我看看就好', 'link': 'https://example.com/721'}
    assert eps[1]['link'] is None


def test_parse_feed_skips_bad_dates_and_handles_missing_notes():
    eps = p._parse_feed(FEED, limit=10)
    assert [e['ep'] for e in eps] == [721, 720, 719]   # 「特別篇」 has no valid date
    assert eps[2]['tagline'] == ''


def test_fetch_latest_episodes_returns_empty_on_failure():
    with mock.patch.object(p.requests, "get", side_effect=Exception("boom")):
        assert p.fetch_latest_episodes() == []


def test_fetch_latest_episodes_parses_response():
    resp = mock.Mock(content=FEED)
    with mock.patch.object(p.requests, "get", return_value=resp):
        assert p.fetch_latest_episodes(1)[0]['ep'] == 721


def test_fmt_report_lists_search_hint_and_handles_empty():
    report = p.fmt_report(p._parse_feed(FEED, limit=2))
    assert "股癌 EP721 重點" in report and "https://example.com/721" in report
    assert "資料無法取得" in p.fmt_report([])


def test_main_prints_report_and_disclaimer(capsys):
    with mock.patch.object(p, "fetch_latest_episodes", return_value=[]) as m, \
         mock.patch.object(sys, "argv", ["podcast.py", "3"]):
        p.main()
    m.assert_called_once_with(3)
    out = capsys.readouterr().out
    assert "資料無法取得" in out and p.DISCLAIMER in out


if __name__ == "__main__":
    import inspect
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            if inspect.signature(fn).parameters:
                print(f"SKIP {name} (needs pytest fixtures; run via `pytest`)")
                continue
            try:
                fn()
                print(f"OK  {name}")
            except Exception as e:
                failures += 1
                print(f"FAIL {name}: {e}")
    print("all checks passed" if not failures else f"{failures} test(s) failed")
    sys.exit(1 if failures else 0)
