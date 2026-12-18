# vendor/day_trader

Unmodified copies of three files from
[Jakeschincariol/day-trader-skill](https://github.com/Jakeschincariol/day-trader-skill)
(commit `3d0f4ef6986f4984b7c6bd46f7ff4f87744c3abd`, 2026-10-20), MIT License — see `LICENSE`.

| file | upstream path | used by bot.py for |
|---|---|---|
| `timemachine.py` | `trader-timemachine/timemachine.py` | Yahoo 60-day 5-min bars, session split, per-slot bar pool (Time Machine odds) |
| `facts.py` | `trader-analyst/facts.py` | SEC XBRL quarterly revenue/EPS/growth + latest filings (earnings context for the LLM) |
| `exit.py` | `trader-exit/exit.py` | ATR + R-multiple stop/target math (structure-based exit suggestion) |

bot.py imports their functions directly (no subprocess, no `trader/` folder files).
The upstream Time Machine replays one session; bot.py chains the same per-slot replay across
sessions (with an overnight-gap pool) to cover a multi-day hold. SEC requests from `facts.py`
go through bot.py's own `SEC_USER_AGENT` and SEC rate limiter.
