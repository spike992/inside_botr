"""
Discord stock-news alert bot with % tracking.

- News sources (switch with FEEDS_ENABLED): Alpaca/Benzinga real-time WebSocket (push),
  SEC 8-K filings (own fast loop, EDGAR_POLL_SECONDS), PR Newswire + GlobeNewswire RSS (POLL_SECONDS)
- The same story from several sources is processed once: the first source to deliver it wins
- Amazon Ergo (Bedrock) decides if an item is a likely upward catalyst
- Posts alerts to a Discord channel, then follow-ups after 15m / 1h / 1d with the % move
  (alerts outside regular market hours are tracked from the next market open)
- Every posted item has an "Ask AI" button for follow-up questions about that news
- New items are analysed in parallel (WORKERS threads) and posted as soon as each one is done
- Market hours, holidays and early closes come from Alpaca's market clock/calendar
- Optional AI paper trading on Alpaca (TRADING_ENABLED=true): strategies "news", "post_earnings",
  "pre_earnings"; bracket orders with hard limits in code; every decision and trade stored in SQLite
- Trade decisions get extras from vendor/day_trader (MIT, day-trader-skill): SEC quarterly numbers for
  earnings trades (facts.py), a structure-based ATR stop/target suggestion (exit.py), and Time Machine odds
  (timemachine.py) for the proposed TP/SL/max-hold — shadow mode unless TM_GATE=true
- Slash commands: /report (hit-rate and avg %), /recent (last alerts), /latency (publish -> post lag),
  /portfolio, /pnl, /decisions, /pause, /resume

Run:  python bot.py
"""
import os, re, json, time, sqlite3, html, asyncio, threading, calendar, math, statistics, random
from concurrent.futures import ThreadPoolExecutor, wait, TimeoutError as FutureTimeout
from datetime import date, datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo

import requests, feedparser, yfinance as yf
import aiohttp                                    # installed with discord.py
import discord
from discord import app_commands
from discord.ext import tasks
from openai import OpenAI
from dotenv import load_dotenv
# MIT-licensed helpers vendored from github.com/Jakeschincariol/day-trader-skill (see vendor/day_trader/README.md)
from vendor.day_trader import timemachine as dt_tm, facts as dt_facts, exit as dt_exit

try:                                             # pip install alpaca-py  (market clock + paper trading)
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (MarketOrderRequest, LimitOrderRequest, TakeProfitRequest, StopLossRequest,
                                         GetCalendarRequest, GetOrdersRequest, GetOrderByIdRequest)
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus, AssetClass
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest, StockLatestQuoteRequest
    from alpaca.data.enums import DataFeed
    from alpaca.common.exceptions import APIError
    HAVE_ALPACA_PY = True
except ImportError:
    HAVE_ALPACA_PY = False
    class APIError(Exception):
        pass

load_dotenv()

# ---------------- config ----------------
DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
CHANNEL_ID = int(os.environ["DISCORD_CHANNEL_ID"])                     # bullish alerts + % follow-ups
NEWS_CHANNEL_ID = int(os.getenv("DISCORD_NEWS_CHANNEL_ID") or CHANNEL_ID)  # all economy news with TL;DR
GUILD_ID = os.getenv("DISCORD_GUILD_ID")          # optional: makes slash commands appear instantly
SEC_UA = os.environ["SEC_USER_AGENT"]             # e.g. "Gasper Test gasper@example.com"
MODEL = os.getenv("MODEL", "global.amazon.ergo-1.0")
MIN_CONF = float(os.getenv("MIN_CONFIDENCE", "0.7"))
POLL_SEC = int(os.getenv("POLL_SECONDS", "30"))              # RSS feeds + % checkpoints
EDGAR_POLL_SEC = int(os.getenv("EDGAR_POLL_SECONDS", "10"))  # SEC 8-K feed
ALPACA_KEY_ID, ALPACA_SECRET = os.getenv("ALPACA_KEY_ID"), os.getenv("ALPACA_SECRET")
ALPACA_NEWS_URL = "wss://stream.data.alpaca.markets/v1beta1/news"
ALL_SOURCES = ("alpaca_benzinga", "prnewswire", "globenewswire", "edgar_8k")
ENABLED = {s.strip() for s in (os.getenv("FEEDS_ENABLED") or ",".join(ALL_SOURCES)).split(",") if s.strip()}
DEDUP_SOURCES = {"alpaca_benzinga", "prnewswire", "globenewswire"}   # EDGAR titles are just company names
DEDUP_WINDOW = 6 * 3600                           # same headline within 6h = same story
# Benzinga recap/opinion headlines skipped before the LLM: comma-separated, case-insensitive regexes
DEFAULT_ALPACA_SKIP = (r"\bwhy\b.*\b(is|are)\b.*\bmoving\b,shares (are )?trading (higher|lower),"
                       r"stocks moving in,price target,analyst,earnings preview")

def _compile_patterns(spec):
    out = []
    for p in (s.strip() for s in spec.split(",")):
        if not p:
            continue
        try:
            out.append(re.compile(p, re.I))
        except re.error as e:
            print(f"ALPACA_SKIP_PATTERNS: bad regex {p!r} ({e}), matching it as plain text")
            out.append(re.compile(re.escape(p), re.I))
    return out
ALPACA_SKIP = _compile_patterns(os.getenv("ALPACA_SKIP_PATTERNS") or DEFAULT_ALPACA_SKIP)
WORKERS = int(os.getenv("WORKERS", "6"))          # items analysed in parallel
SEC_MIN_INTERVAL = 0.125                          # <= 8 req/s to sec.gov (fair-access limit is 10)
CHECKPOINTS = {15: "15m", 60: "1h", 1440: "1d"}   # minutes after alert (or after next open)
BENCH = "SPY"
MAX_TRIES = 3                                     # LLM attempts per item before giving up

ET = ZoneInfo("America/New_York")

def _env_bool(name, default="false"):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")

# ---- paper trading (hard limits: enforced in code, the LLM cannot override them) ----
TRADING_ENABLED = _env_bool("TRADING_ENABLED")
MAX_USD_PER_TRADE = float(os.getenv("MAX_USD_PER_TRADE", "1000"))
MAX_OPEN_POSITIONS = int(os.getenv("MAX_OPEN_POSITIONS", "5"))
MAX_DAILY_LOSS_USD = float(os.getenv("MAX_DAILY_LOSS_USD", "300"))
MAX_PRE_EARNINGS_POSITIONS = 2
TRADE_LOOP_SEC = int(os.getenv("TRADE_LOOP_SECONDS", "60"))        # fills / exits / queue / pre-earnings
QUEUE_WINDOW_MIN = 30                             # queued off-hours buys must run within 30 min of the open
QUEUED_MAX_GAP_PCT = float(os.getenv("QUEUED_MAX_GAP_PCT", "10"))  # skip a queued buy that gapped up more
PRE_EARNINGS_MINUTES_BEFORE_CLOSE = int(os.getenv("PRE_EARNINGS_MINUTES_BEFORE_CLOSE", "30"))
PRE_EARNINGS_WINDOW_MIN = int(os.getenv("PRE_EARNINGS_WINDOW_MINUTES", "15"))  # after that: missed, skip
PRE_EARNINGS_MAX_CANDIDATES = int(os.getenv("PRE_EARNINGS_MAX_CANDIDATES", "15"))  # LLM calls per day
PRE_EARNINGS_WATCHLIST = [s.strip().upper() for s in os.getenv("PRE_EARNINGS_WATCHLIST", "").split(",") if s.strip()]
FINNHUB_KEY = os.getenv("FINNHUB_KEY")
# clamps for the LLM's bracket parameters
TP_RANGE, SL_RANGE, HOLD_RANGE = (1.0, 50.0), (1.0, 25.0), (1, 30)
# ---- optional extended-hours trading (news buys + all exits; pre-earnings stays regular-hours only) ----
EXTENDED_HOURS_TRADING = _env_bool("EXTENDED_HOURS_TRADING")
EXT_ALL_SESSIONS = ("pre", "after", "overnight")
EXT_SESSIONS = {s.strip().lower() for s in os.getenv("EXTENDED_SESSIONS", "pre,after").split(",") if s.strip()}
EXT_LIMIT_BUFFER_PCT = float(os.getenv("EXT_LIMIT_BUFFER_PCT", "0.5"))   # buy: ask + x%, sell: bid - x%
EXT_FILL_TIMEOUT_MIN = float(os.getenv("EXT_FILL_TIMEOUT_MIN", "10"))     # unfilled limit -> cancel
EXT_MAX_SPREAD_PCT = float(os.getenv("EXT_MAX_SPREAD_PCT", "2"))          # wider spread -> no buy
# ---- day-trader-skill extras: Time Machine odds (shadow by default), structure-based exits, SEC facts ----
TM_GATE = _env_bool("TM_GATE")                                # false = shadow: record + show, never block
TM_MIN_EDGE = float(os.getenv("TM_MIN_EDGE", "0.05"))         # gate: skip if p_target_first - p_stop_first < this
TM_MAX_SECONDS = float(os.getenv("TM_MAX_SECONDS", "20"))     # runtime cap incl. the data fetch (fewer replays)
TM_REPLAYS, TM_MIN_REPLAYS, TM_SEED, TM_WINDOW = 10000, 200, 19, 2   # timemachine.py defaults
EXIT_ATR_MULT = float(os.getenv("EXIT_ATR_MULT", "2"))        # structure stop: K x daily ATR(14) below entry
EXIT_TARGET_R = float(os.getenv("EXIT_TARGET_R", "2"))        # structure target: entry + R x that risk

# paper=True is hard-coded: this bot never talks to a live trading account
alpaca = data_client = None
if HAVE_ALPACA_PY and ALPACA_KEY_ID and ALPACA_SECRET:
    alpaca = TradingClient(ALPACA_KEY_ID, ALPACA_SECRET, paper=True)       # paper-api.alpaca.markets
    data_client = StockHistoricalDataClient(ALPACA_KEY_ID, ALPACA_SECRET)

FEEDS = {
    "prnewswire": "https://www.prnewswire.com/rss/news-releases-list.rss",
    "globenewswire": "https://www.globenewswire.com/RssFeed/orgclass/1/feedTitle/GlobeNewswire%20-%20News%20about%20Public%20Companies",
    "edgar_8k": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&company=&dateb=&owner=include&start=0&count=40&output=atom",
}
EDGAR_ITEMS = ("1.01", "2.01", "2.02", "7.01", "8.01")
RSS_SOURCES = [s for s in ("prnewswire", "globenewswire") if s in ENABLED]

# Any OpenAI-compatible endpoint works (Bedrock by default, or e.g. OpenRouter)
llm = OpenAI(
    api_key=os.getenv("LLM_API_KEY") or os.environ["AWS_BEARER_TOKEN_BEDROCK"],
    base_url=os.getenv("LLM_BASE_URL", "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"),
)
REASONING = os.getenv("REASONING_EFFORT", "low")   # set to "off" for models without reasoning
SEC_HEADERS = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}

PROMPT = """You screen corporate news for short-term US stock price catalysts.
Read the item and answer ONLY with JSON:
{"relevant": true | false, "tldr": "<1-2 plain sentences: what happened and why it matters>",
 "ticker": "<US ticker or null>", "event": "<short label, e.g. acquisition target, earnings beat, FDA approval, contract win>",
 "direction": "up" | "down" | "neutral", "confidence": <0..1>, "reason": "<one sentence>",
 "earnings_beat": true | false}
relevant = economy/markets/business news an investor would care about (earnings, deals, guidance, contracts,
regulatory decisions, layoffs, financing, macro data). Not relevant: awards, webinars, conference appearances,
product marketing fluff, law-firm "investigation" ads.
earnings_beat = true only if this is the company's own quarterly/annual results release and it beat
consensus estimates (EPS and/or revenue); otherwise false.
Rules: ticker must be the company whose stock would move (for M&A: the target usually moves up).
Use null ticker if not a US-listed company. Be conservative; routine PR = neutral."""

ANSWER_PROMPT = """You are a markets assistant in a Discord server. People ask follow-up questions about
the news item below. Ground your answer in the item text. You may add general finance/market knowledge,
but say clearly when something is not stated in the item or when you are unsure, and never invent figures.
Keep answers under 180 words, plain text. Don't tell people to buy or sell."""

TRADE_PROMPT = f"""You manage a small PAPER stock-trading account (long only, no margin, no options) and decide
whether to open a position right now. Answer ONLY with JSON:
{{"action": "buy" | "skip", "usd": <dollars to invest>, "take_profit_pct": <% above entry>,
 "stop_loss_pct": <% below entry>, "max_hold_days": <whole days>, "exit_source": "own" | "structure",
 "reason": "<1-2 sentences>"}}
A STRUCTURE-BASED EXIT SUGGESTION (stop/target from the stock's daily ATR) may be given. Compare it with your own
levels: "exit_source": "structure" uses its percentages exactly, "own" uses your take_profit_pct/stop_loss_pct.
Hard limits are enforced in code and you cannot exceed them: max ${MAX_USD_PER_TRADE:.0f} per trade,
max {MAX_OPEN_POSITIONS} open positions, one position per ticker, max {MAX_PRE_EARNINGS_POSITIONS} pre-earnings positions,
no new trades after a ${MAX_DAILY_LOSS_USD:.0f} daily loss. take_profit_pct {TP_RANGE[0]:g}-{TP_RANGE[1]:g},
stop_loss_pct {SL_RANGE[0]:g}-{SL_RANGE[1]:g}, max_hold_days {HOLD_RANGE[0]}-{HOLD_RANGE[1]}.
Every buy is a bracket order: market buy + take-profit limit + stop-loss at your percentages.
Skip when the news is likely already priced in, the stock is illiquid or a penny stock, the edge is unclear,
or the risk/reward is poor. Size down when less sure. Skipping is a perfectly good answer."""

# ---------------- db (shared between threads) ----------------
db = sqlite3.connect(os.getenv("DB_PATH", "bot.db"), check_same_thread=False)
lock = threading.Lock()
with lock:
    db.executescript("""
    CREATE TABLE IF NOT EXISTS seen (id TEXT PRIMARY KEY);
    CREATE TABLE IF NOT EXISTS alerts (
      id INTEGER PRIMARY KEY, ts REAL, source TEXT, title TEXT, link TEXT,
      ticker TEXT, event TEXT, confidence REAL, notified INTEGER, p0 REAL, b0 REAL);
    CREATE TABLE IF NOT EXISTS checks (
      alert_id INTEGER, minutes INTEGER, price REAL, bench REAL, pct REAL, excess REAL,
      PRIMARY KEY (alert_id, minutes));
    CREATE TABLE IF NOT EXISTS items (
      id INTEGER PRIMARY KEY, ts REAL, source TEXT, title TEXT, link TEXT,
      ticker TEXT, text TEXT, analysis TEXT);
    CREATE TABLE IF NOT EXISTS msgmap (message_id INTEGER PRIMARY KEY, item_id INTEGER);
    CREATE TABLE IF NOT EXISTS qa (item_id INTEGER, ts REAL, user TEXT, question TEXT, answer TEXT);
    -- one row per story (normalised headline); first_source won the race
    CREATE TABLE IF NOT EXISTS headlines (
      id INTEGER PRIMARY KEY, norm TEXT, first_source TEXT, first_ts REAL, item_key TEXT);
    CREATE INDEX IF NOT EXISTS headlines_norm ON headlines(norm);
    -- when each source delivered each story
    CREATE TABLE IF NOT EXISTS arrivals (
      story_id INTEGER, source TEXT, arrival_ts REAL, pub_ts REAL, PRIMARY KEY (story_id, source));
    -- paper trading
    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    -- every trade decision, including skips. status: skipped | queued | approved | executed | blocked |
    -- expired | error
    CREATE TABLE IF NOT EXISTS decisions (
      id INTEGER PRIMARY KEY, ts REAL, strategy TEXT, ticker TEXT, alert_id INTEGER, item_id INTEGER,
      action TEXT, usd REAL, take_profit_pct REAL, stop_loss_pct REAL, max_hold_days INTEGER, reason TEXT,
      price REAL, status TEXT, note TEXT, execute_after REAL);
    -- status: pending (order sent) | open (filled) | closing (max-hold sell sent) | closed | cancelled
    CREATE TABLE IF NOT EXISTS trades (
      id INTEGER PRIMARY KEY, decision_id INTEGER, strategy TEXT, ticker TEXT, qty REAL, order_id TEXT,
      status TEXT, submitted_ts REAL, entry_ts REAL, entry_price REAL, tp_price REAL, sl_price REAL,
      max_hold_days INTEGER, exit_order_id TEXT, exit_ts REAL, exit_price REAL, exit_reason TEXT,
      pnl REAL, pnl_pct REAL, spy_entry REAL, spy_exit REAL, reason TEXT);
    -- pre-earnings candidates. status: pending | skipped | bought | missed | blocked | error
    CREATE TABLE IF NOT EXISTS earnings (
      symbol TEXT, report_date TEXT, timing TEXT, buy_day TEXT, eps_estimate REAL, revenue_estimate REAL,
      source TEXT, status TEXT, reason TEXT, fetched_day TEXT, PRIMARY KEY (symbol, report_date));
    """)
    # migrate older databases
    # alerts.session: regular | pre | post | closed;  base_ts: time % tracking starts;  p_prev: last price at alert
    # items.pub_ts: feed publish time (UTC epoch);  posted_ts: when it was posted to Discord
    for table, col in (("alerts", "session TEXT"), ("alerts", "base_ts REAL"), ("alerts", "p_prev REAL"),
                       ("alerts", "item_id INTEGER"), ("items", "pub_ts REAL"), ("items", "posted_ts REAL"),
                       # trades: session = entry session (pre/regular/after/overnight); managed = 1 when the
                       # bot itself watches take-profit/stop-loss (no bracket legs); exit_intent = why an exit
                       # order was sent; orig_qty/partial_pnl = partially filled exit orders
                       ("trades", "session TEXT"), ("trades", "exit_session TEXT"), ("trades", "entry_type TEXT"),
                       ("trades", "managed INTEGER DEFAULT 0"), ("trades", "exit_intent TEXT"),
                       ("trades", "exit_submitted_ts REAL"), ("trades", "orig_qty REAL"),
                       ("trades", "partial_pnl REAL DEFAULT 0"),
                       # decisions: which exits were used (own | structure) + the structure suggestion, and the
                       # Time Machine odds for the proposed TP/SL/max-hold (edge = p_target_first - p_stop_first)
                       ("decisions", "exit_source TEXT"), ("decisions", "struct_tp_pct REAL"),
                       ("decisions", "struct_sl_pct REAL"), ("decisions", "p_target_first REAL"),
                       ("decisions", "p_stop_first REAL"), ("decisions", "p_neither REAL"),
                       ("decisions", "tm_edge REAL"), ("decisions", "tm_replays INTEGER"),
                       ("decisions", "tm_note TEXT")):
        try:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        except sqlite3.OperationalError:
            pass                          # column already exists
    db.commit()

def q(sql, args=(), commit=False):
    with lock:
        cur = db.execute(sql, args)
        rows = cur.fetchall()
        if commit:
            db.commit()
        return rows

def q_insert(sql, args):
    """INSERT and return the new row id atomically (safe with parallel workers)."""
    with lock:
        cur = db.execute(sql, args)
        db.commit()
        return cur.lastrowid

def is_seen(key):
    return bool(q("SELECT 1 FROM seen WHERE id=?", (key,)))

def mark_seen(key):
    q("INSERT OR IGNORE INTO seen VALUES (?)", (key,), commit=True)

# ---------------- helpers ----------------
def strip_html(s):
    s = re.sub(r"<(script|style).*?</\1>", " ", s or "", flags=re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()

def price(sym):
    try:
        p = yf.Ticker(sym).fast_info["last_price"]
        return float(p) if p else None
    except Exception:
        return None

_sec_lock, _sec_next = threading.Lock(), 0.0
def sec_get(url, timeout=20):
    """GET from sec.gov, rate-limited across all threads, always with the SEC User-Agent."""
    global _sec_next
    with _sec_lock:
        wait = _sec_next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _sec_next = time.monotonic() + SEC_MIN_INTERVAL
    return requests.get(url, headers=SEC_HEADERS, timeout=timeout)

def parse_iso(s):
    """'2026-12-09T14:30:05Z' (or with fractional seconds / offset) -> UTC epoch, or None."""
    if not s:
        return None
    try:
        d = datetime.fromisoformat(re.sub(r"\.\d+", "", str(s)).replace("Z", "+00:00"))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return None

def norm_headline(title):
    return re.sub(r"[\W_]+", "", (title or "").lower())[:80]

def claim(key, src, title, pub_ts):
    """Record that src delivered this story now. True = process it; False = a source already
    delivered the same story (it was first), so this one is a duplicate."""
    now = time.time()
    norm = norm_headline(title)
    if src not in DEDUP_SOURCES or len(norm) < 20:
        norm = "key:" + key               # never deduplicated (too short / not a headline)
    with lock:
        row = db.execute("SELECT id, first_source, first_ts, item_key FROM headlines "
                         "WHERE norm=? AND first_ts>? ORDER BY first_ts DESC LIMIT 1",
                         (norm, now - DEDUP_WINDOW)).fetchone()
        if row is None:
            sid = db.execute("INSERT INTO headlines (norm,first_source,first_ts,item_key) VALUES (?,?,?,?)",
                             (norm, src, now, key)).lastrowid
        else:
            sid = row[0]
        db.execute("INSERT OR IGNORE INTO arrivals VALUES (?,?,?,?)", (sid, src, now, pub_ts))
        db.commit()
    if row is None or row[3] == key:      # first arrival, or a retry of the winning item
        return True
    print(f"dup   {src:<15} duplicate from {src}, +{now - row[2]:.0f}s later than {row[1]}: {title[:60]}")
    return False

def published_ago(pub_ts):
    if not pub_ts:
        return "publish time unknown"
    mins = max(0.0, time.time() - pub_ts) / 60
    return "published <1 min ago" if mins < 1 else f"published {mins:.0f} min ago"

def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

# ---------------- market clock & calendar (Alpaca) ----------------
_mkt_lock = threading.Lock()
_clock = {"at": 0.0, "val": None}
_cal = {"day": None, "val": None, "tried": 0.0}
_mkt_warned = [0.0]

def _warn_market(msg):
    if time.time() - _mkt_warned[0] > 600:
        _mkt_warned[0] = time.time()
        print(f"WARNING Alpaca market clock/calendar unreachable: {msg} — NO TRADING until it is; "
              "% tracking falls back to 9:30-16:00 ET weekdays")

def _epoch(v, day=None):
    """Alpaca datetime / 'HH:MM' string (with its calendar day) -> UTC epoch. Naive times are ET."""
    if v is None:
        return None
    if isinstance(v, str):
        v = datetime.combine(day, dtime.fromisoformat(v)) if len(v) <= 8 and day else datetime.fromisoformat(v)
    elif isinstance(v, dtime):
        v = datetime.combine(day, v)
    if v.tzinfo is None:
        v = v.replace(tzinfo=ET)
    return v.timestamp()

def market_clock(max_age=60):
    """{'is_open', 'next_open', 'next_close'} (epochs) from Alpaca /v2/clock, cached max_age seconds.
    None if Alpaca isn't configured or can't be reached."""
    if alpaca is None:
        return None
    with _mkt_lock:
        val, at = _clock["val"], _clock["at"]
        if time.time() - at < (max_age if val else min(max_age, 15)):
            return val
        try:
            c = alpaca.get_clock()
            val = {"is_open": bool(c.is_open), "next_open": _epoch(c.next_open),
                   "next_close": _epoch(c.next_close)}
        except Exception as e:
            _warn_market(f"clock: {e!r}")
            val = None
        _clock.update(val=val, at=time.time())
        return val

def is_open_now(clock):
    return bool(clock and clock["is_open"] and time.time() < clock["next_close"])

def trading_calendar():
    """{date: (open_ts, close_ts)} from Alpaca /v2/calendar for ~1 week back to ~2 weeks ahead
    (real hours: holidays and early closes included). Refreshed daily. None if unavailable."""
    if alpaca is None:
        return None
    today = datetime.fromtimestamp(time.time(), ET).date()
    with _mkt_lock:
        if _cal["day"] != today and time.time() - _cal["tried"] > 300:
            _cal["tried"] = time.time()
            try:
                days = alpaca.get_calendar(GetCalendarRequest(start=today - timedelta(days=7),
                                                              end=today + timedelta(days=14)))
                val, ses = {}, {}
                for d in days:
                    day = d.date if isinstance(d.date, date) else date.fromisoformat(str(d.date))
                    val[day] = (_epoch(d.open, day), _epoch(d.close, day))
                    # extended session bounds (pre-market start, after-hours end), HHMM strings
                    ses[day] = (_hhmm(day, getattr(d, "session_open", None)),
                                _hhmm(day, getattr(d, "session_close", None)))
                _cal.update(val=val, sessions=ses, day=today)
            except Exception as e:
                _warn_market(f"calendar: {e!r}")
        return _cal["val"]                # may be yesterday's copy if today's refresh failed

def _hhmm(day, s):
    """Alpaca calendar 'HHMM' (or 'HH:MM') on `day` -> epoch, or None."""
    s = str(s or "").replace(":", "")
    if len(s) != 4 or not s.isdigit():
        return None
    return _epoch(datetime.combine(day, dtime(int(s[:2]), int(s[2:]))))

def trading_session(ts=None):
    """regular | pre | after | overnight | closed, all from Alpaca's calendar (open/close and
    session_open/session_close). Overnight = from the session-close time on the evening before a trading
    day until that day's session open. None if the calendar is unavailable (=> no extended trading)."""
    ts = time.time() if ts is None else ts
    cal = trading_calendar()
    ses = _cal.get("sessions")
    if not cal or not ses:
        return None
    d = datetime.fromtimestamp(ts, ET).date()
    if d in cal:
        o, c = cal[d]
        so, sc = ses.get(d, (None, None))
        if o <= ts < c:
            return "regular"
        if so and so <= ts < o:
            return "pre"
        if sc and c <= ts < sc:
            return "after"
    for day in (d, d + timedelta(days=1)):
        so, sc = ses.get(day, (None, None))
        if day in cal and so and sc:
            start = _epoch(datetime.combine(day - timedelta(days=1), datetime.fromtimestamp(sc, ET).time()))
            if start <= ts < so:
                return "overnight"
    return "closed"

def prev_trading_day(d):
    cal = trading_calendar() or {}
    earlier = [x for x in cal if x < d]
    return max(earlier) if earlier else None

# fallback ONLY for % tracking when Alpaca is unreachable — never used for orders
_FALLBACK_OPEN, _FALLBACK_CLOSE = dtime(9, 30), dtime(16, 0)

def _fallback_session(ts):
    d = datetime.fromtimestamp(ts, ET)
    if d.weekday() >= 5:
        return "closed"
    if d.time() < _FALLBACK_OPEN:
        return "pre"
    return "regular" if d.time() < _FALLBACK_CLOSE else "post"

def _fallback_next_open(ts):
    d = datetime.fromtimestamp(ts, ET)
    day = d.date()
    if d.weekday() >= 5 or d.time() >= _FALLBACK_OPEN:
        day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, _FALLBACK_OPEN, ET).timestamp()

def market_session(ts):
    """regular | pre | post | closed, from Alpaca's calendar (fallback: fixed hours)."""
    cal = trading_calendar()
    d = datetime.fromtimestamp(ts, ET).date()
    if not cal or not (min(cal) <= d <= max(cal)):
        return _fallback_session(ts)
    if d not in cal:
        return "closed"                   # weekend or holiday
    o, c = cal[d]
    if ts < o:
        return "pre"
    return "regular" if ts < c else "post"

def next_open(ts):
    cal = trading_calendar()
    later = [o for o, _ in (cal or {}).values() if o > ts]
    return min(later) if later else _fallback_next_open(ts)

def chat(messages, max_tokens):
    kw = {} if REASONING == "off" else {"reasoning_effort": REASONING}
    r = llm.chat.completions.create(model=MODEL, messages=messages, max_completion_tokens=max_tokens, **kw)
    return r.choices[0].message.content or ""

def extract_json(s, keys=("direction", "relevant")):
    """First JSON object in s containing one of `keys` (tolerates extra text/braces)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(s, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and any(k in obj for k in keys):
            return obj
    return None

def classify(text):
    out = chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": text[:6000]}], 8192)
    return extract_json(out)

_cik_map, _cik_tried = None, 0.0
def cik_map():
    """CIK -> ticker map, or None if SEC is unreachable (retried every 10 min, never cached as empty)."""
    global _cik_map, _cik_tried
    if _cik_map is None and time.time() - _cik_tried > 600:
        _cik_tried = time.time()
        try:
            data = sec_get("https://www.sec.gov/files/company_tickers.json", timeout=30).json()
            _cik_map = {int(v["cik_str"]): v["ticker"] for v in data.values()}
        except Exception as e:
            print(f"CIK map fetch failed (retry in 10 min): {e}")
    return _cik_map

def edgar_text(index_url):
    try:
        idx = sec_get(index_url).text
        links = re.findall(r'href="(/Archives/edgar/data/[^"]+\.htm)"', idx)
        ex = [l for l in links if re.search(r"ex-?99", l, re.I)]
        if ex:
            doc = sec_get("https://www.sec.gov" + ex[0]).text
            return strip_html(doc)[:5000]
    except Exception:
        pass
    return ""

# ---------------- one polling cycle (runs in a worker thread) ----------------
primed = set()      # feeds whose existing backlog has been marked seen since startup

def feed_items(src):
    """Yields (key, src, title, summary, link, hint, pub_ts) for one polled feed.
    Items yielded are NOT marked seen yet."""
    try:
        if src == "edgar_8k":
            resp = sec_get(FEEDS[src])
        else:
            resp = requests.get(FEEDS[src], headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        feed = feedparser.parse(resp.content)
    except Exception as e:
        print(f"[{src}] fetch error: {e}"); return
    first = src not in primed
    for e in feed.entries:
        key = e.get("id") or e.get("link")
        if not key or is_seen(key):
            continue
        if first:                         # first successful fetch: only mark the backlog as seen
            mark_seen(key); continue
        title, summary, link = e.get("title", ""), strip_html(e.get("summary", "")), e.get("link", "")
        pp = e.get("published_parsed") or e.get("updated_parsed")     # struct_time in UTC
        pub_ts = calendar.timegm(pp) if pp else None
        hint = None
        if src == "edgar_8k":
            m = re.search(r"\((\d{10})\)", title)
            if not m or not any(f"Item {i}" in summary for i in EDGAR_ITEMS):
                mark_seen(key); continue
            cmap = cik_map()
            if cmap is None:
                continue                  # SEC map unavailable: leave unseen, retry next cycle
            hint = cmap.get(int(m.group(1)))
            if not hint:
                mark_seen(key); continue
            # the exhibit text is downloaded later in process(), in parallel
        elif not re.search(r"(NYSE|NASDAQ|Nasdaq|NYSE American|OTC)\s*:", title + " " + summary):
            mark_seen(key); continue
        yield key, src, title, summary, link, hint, pub_ts
    primed.add(src)

def save_item(src, title, link, tic, text, c, pub_ts):
    return q_insert("INSERT INTO items (ts,source,title,link,ticker,text,analysis,pub_ts) VALUES (?,?,?,?,?,?,?,?)",
                    (time.time(), src, title, link, tic, text[:6000], json.dumps(c), pub_ts))

def process(src, title, summary, link, hint, pub_ts):
    """Runs in a worker thread. Returns a list of (channel_id, embed, item_id) to post,
    or None if the LLM step failed."""
    if src == "edgar_8k":
        summary += "\n" + edgar_text(link)
    text = f"SOURCE: {src}\nTITLE: {title}\n" + (f"KNOWN TICKER: {hint}\n" if hint else "") + f"TEXT: {summary}"
    try:
        c = classify(text)
    except Exception as e:
        print("LLM error:", e); return None
    if not c:
        print(f"LLM returned no usable JSON: {title[:80]}"); return None
    tldr = str(c.get("tldr") or "").strip()
    direction = c.get("direction", "neutral")
    event = str(c.get("event") or "News")
    tic = str(c.get("ticker") or "").upper().replace(".", "-") or None
    conf = to_float(c.get("confidence"))

    # 1) bullish alert (tracked for %)
    if direction == "up" and tic:
        now = time.time()
        last = price(tic)
        if last is None:
            print(f"skip  {tic:<6} no price (yfinance) {title[:70]}")
        else:
            notify = conf >= MIN_CONF
            session = market_session(now)
            if session == "regular":
                p0, b0, base_ts, p_prev = last, price(BENCH), now, None
            else:                         # stale quote now; base price is taken at the next open
                p0, b0, base_ts, p_prev = None, None, next_open(now), last
            item_id = save_item(src, title, link, tic, text, c, pub_ts)
            alert_id = q_insert("INSERT INTO alerts (ts,source,title,link,ticker,event,confidence,notified,p0,b0,"
                                "session,base_ts,p_prev,item_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (now, src, title, link, tic, event, conf, int(notify), p0, b0, session,
                                 base_ts, p_prev, item_id))
            print(f"{'ALERT' if notify else 'track'} {tic} {conf:.2f} [{session}] {title[:80]}")
            if notify and TRADING_ENABLED and alpaca is not None:
                # separate pool task, so the trade decision never delays the alert post
                executor.submit(trade_on_alert, alert_id, item_id, tic, c).add_done_callback(_log_worker_error)
            if notify:
                emb = discord.Embed(title=f"📈 {tic} — {event}"[:256], url=link or None,
                                    description=f"**{title[:240]}**\n{tldr}\n*Why bullish:* "
                                                f"{c.get('reason', '')}"[:4000],
                                    color=0x2ecc71)
                emb.add_field(name="Confidence", value=f"{conf:.2f}")
                if session == "regular":
                    emb.add_field(name="Price at alert", value=f"{p0:.2f}")
                else:
                    emb.add_field(name="Last price", value=f"{last:.2f}")
                    emb.add_field(name="Tracking", value=f"from next open ({session}-market alert)")
                emb.set_footer(text=f"{src} · {published_ago(pub_ts)}")
                return [(CHANNEL_ID, emb, item_id)]   # don't duplicate it in the news feed

    # 2) every other relevant economy item -> news feed with TL;DR
    if c.get("relevant"):
        icon, color = {"up": ("🟢", 0x2ecc71), "down": ("🔴", 0xe74c3c)}.get(direction, ("⚪", 0x95a5a6))
        head = f"{icon} {tic + ' — ' if tic else ''}{event}"
        emb = discord.Embed(title=head[:250], url=link or None,
                            description=(tldr or title[:240])[:4000], color=color)
        emb.set_footer(text=f"{src} · {published_ago(pub_ts)} · {title[:150]}")
        item_id = save_item(src, title, link, tic, text, c, pub_ts)
        print(f"news  {tic or '-':<6} {direction:<7} {title[:80]}")
        return [(NEWS_CHANNEL_ID, emb, item_id)]
    print(f"skip  {tic or '-':<6} irrelevant {title[:80]}")
    return []

def run_checks():
    msgs, now = [], time.time()
    rows = q("SELECT id, COALESCE(base_ts, ts), ticker, p0, b0, notified, p_prev FROM alerts "
             "WHERE COALESCE(base_ts, ts) > ?", (now - 2 * 86400,))
    for aid, t0, tic, p0, b0, notified, p_prev in rows:
        if now < t0:
            continue                      # off-hours alert, market not open yet
        if p0 is None:                    # first poll after the open: set the base price
            p0, b0 = price(tic), price(BENCH)
            if p0 is None:
                continue
            q("UPDATE alerts SET p0=?, b0=? WHERE id=?", (p0, b0, aid), commit=True)
            if notified and p_prev:
                gap = (p0 / p_prev - 1) * 100
                msgs.append((CHANNEL_ID, f"🔔 **{tic}** market open: {p0:.2f} "
                                         f"(**{gap:+.2f}%** vs price at alert) — tracking % from here", None))
        for mins, label in CHECKPOINTS.items():
            if now < t0 + mins * 60 or q("SELECT 1 FROM checks WHERE alert_id=? AND minutes=?", (aid, mins)):
                continue
            p, b = price(tic), price(BENCH)
            if p is None or b is None or not b0:
                continue                  # need both prices, otherwise "vs SPY" would be wrong
            pct = (p / p0 - 1) * 100
            excess = pct - (b / b0 - 1) * 100
            q("INSERT INTO checks VALUES (?,?,?,?,?,?)", (aid, mins, p, b, pct, excess), commit=True)
            if notified:
                icon = "🟢" if pct > 0 else "🔴"
                msgs.append((CHANNEL_ID, f"{icon} **{tic}** after {label}: **{pct:+.2f}%** "
                                         f"(vs {BENCH} {excess:+.2f}%)", None))
    return msgs

fails, fails_lock = {}, threading.Lock()     # item key -> failed LLM attempts
inflight, inflight_lock = set(), threading.Lock()
executor = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="item")

def handle_item(loop, key, src, title, summary, link, hint, pub_ts, push):
    """Worker thread: analyse one item and post it to Discord the moment it's done."""
    try:
        while True:
            try:
                res = process(src, title, summary, link, hint, pub_ts)
            except Exception as e:        # one bad item must not affect the others
                print(f"process error: {e!r} — {title[:80]}"); res = None
            if res is not None:
                break
            with fails_lock:
                fails[key] = n = fails.get(key, 0) + 1
            if n >= MAX_TRIES:
                print(f"giving up after {MAX_TRIES} tries: {title[:80]}"); res = []
                break
            if not push:
                return                    # polled item stays unseen -> retried on the next poll
            time.sleep(5 * n)             # pushed item won't be delivered again: retry here
        with fails_lock:
            fails.pop(key, None)
        mark_seen(key)
        if not res:
            return
        try:
            sent = asyncio.run_coroutine_threadsafe(send_posts(res), loop).result(timeout=120)
        except Exception as e:
            print(f"post error: {e!r} — {title[:80]}"); return
        for item_id, posted_ts in sent:
            q("UPDATE items SET posted_ts=? WHERE id=?", (posted_ts, item_id), commit=True)
            lag = f"{posted_ts - pub_ts:.0f}s" if pub_ts else "unknown"
            print(f"lag   {src:<15} {lag:>7}  {title[:70]}")
    finally:
        with inflight_lock:
            inflight.discard(key)

def _log_worker_error(fut):
    if fut.exception():
        print("worker error:", repr(fut.exception()))

def dispatch(loop, key, src, title, summary, link, hint, pub_ts, push=False):
    """Entry point for every new item from any source: dedup, then analyse in the thread pool.
    Returns the Future, or None if the item was skipped."""
    with inflight_lock:
        if key in inflight:
            return None
        inflight.add(key)
    try:
        first = claim(key, src, title, pub_ts)
    except Exception:
        with inflight_lock:
            inflight.discard(key)
        raise
    if not first:
        mark_seen(key)
        with inflight_lock:
            inflight.discard(key)
        return None
    fut = executor.submit(handle_item, loop, key, src, title, summary, link, hint, pub_ts, push)
    fut.add_done_callback(_log_worker_error)
    return fut

def poll_feeds(loop, sources, label):
    """Runs in a thread: fetch the given polled feeds and analyse new items in parallel."""
    t0 = time.monotonic()
    futs = []
    for src in sources:
        for key, *it in feed_items(src):  # workers start while later feeds are still being fetched
            f = dispatch(loop, key, *it)
            if f:
                futs.append(f)
    wait(futs)                            # so the next poll can't pick up in-flight items
    if futs:
        print(f"-- [{label}] checked {len(futs)} new item(s) with Ergo, cycle took {time.monotonic() - t0:.1f}s")

_last_prune = 0.0
def track():
    """% checkpoints (+ hourly cleanup of old dedup rows). Returns follow-up posts."""
    global _last_prune
    if time.time() - _last_prune > 3600:
        _last_prune = time.time()
        cutoff = _last_prune - 8 * 86400
        q("DELETE FROM arrivals WHERE arrival_ts < ?", (cutoff,), commit=True)
        q("DELETE FROM headlines WHERE first_ts < ?", (cutoff,), commit=True)
    return run_checks()

def on_alpaca_news(loop, m):
    """Called on the event loop for each Alpaca news message (T == "n")."""
    title = (m.get("headline") or "").strip()
    if m.get("id") is None or not title:
        return
    key = f"alpaca:{m['id']}"
    if is_seen(key):                      # Alpaca re-sends a story when it's updated
        return
    syms = [str(s).upper() for s in (m.get("symbols") or [])]
    # cheap pre-filter (like the RSS exchange-tag check): no LLM call for these
    skip = "no symbols" if not syms else next((f"/{p.pattern}/" for p in ALPACA_SKIP if p.search(title)), None)
    if skip:
        mark_seen(key)                    # also ignores later updates of the same story
        print(f"prefilter skip  alpaca  {skip}: {title[:70]}")
        return
    body =" ".join(x for x in (m.get("summary") or "", strip_html(m.get("content") or "")) if x)
    summary = (f"SYMBOLS: {', '.join(syms[:10]) or 'none'}\n"
               f"ORIGINAL SOURCE: {m.get('source') or 'unknown'}\n{body}")[:5000]
    dispatch(loop, key, "alpaca_benzinga", title, summary, m.get("url") or "",
             syms[0] if syms else None, parse_iso(m.get("created_at")), push=True)

async def alpaca_news():
    """Long-lived task: Alpaca real-time news stream with reconnect + exponential backoff."""
    loop = asyncio.get_running_loop()
    backoff = 1
    while True:
        reason = "closed"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(ALPACA_NEWS_URL, heartbeat=30) as ws:
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.ERROR:
                            reason = f"socket error {ws.exception()!r}"; break
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        data = json.loads(msg.data)
                        for m in data if isinstance(data, list) else [data]:
                            t = m.get("T")
                            if t == "n":
                                try:
                                    on_alpaca_news(loop, m)
                                except Exception as e:
                                    print(f"[alpaca] bad news message: {e!r}")
                            elif t == "success" and m.get("msg") == "connected":
                                await ws.send_json({"action": "auth", "key": ALPACA_KEY_ID,
                                                    "secret": ALPACA_SECRET})
                            elif t == "success" and m.get("msg") == "authenticated":
                                await ws.send_json({"action": "subscribe", "news": ["*"]})
                            elif t == "subscription":
                                print(f"[alpaca] connected, subscribed to news {m.get('news')}")
                                backoff = 1
                            elif t == "error":
                                print(f"[alpaca] error {m.get('code')}: {m.get('msg')}")
                    if reason == "closed":
                        reason = f"closed by server (code {ws.close_code})"
        except asyncio.CancelledError:
            raise
        except Exception as e:
            reason = repr(e)
        print(f"[alpaca] disconnected: {reason} — reconnecting in {backoff}s")
        await asyncio.sleep(backoff)
        backoff = min(backoff * 2, 300)

# ---------------- paper trading (Alpaca) ----------------
trade_lock = threading.RLock()          # limit checks + order placement happen one at a time
bot_loop = None                         # set in on_ready; lets threads post to Discord
OPEN_STATUSES = "('pending','open','closing')"
EXIT_LABELS = {"take_profit": "take-profit hit", "stop_loss": "stop-loss hit",
               "max_hold": "max hold time reached", "external": "closed outside the bot"}

def setting(key, default=None):
    rows = q("SELECT value FROM settings WHERE key=?", (key,))
    return rows[0][0] if rows else default

def set_setting(key, value):
    q("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, str(value)), commit=True)

def et_today():
    return datetime.fromtimestamp(time.time(), ET).date()

def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None

def ev(x):
    """Enum or string -> lowercase string, e.g. OrderStatus.FILLED -> 'filled'."""
    return str(getattr(x, "value", x) or "").lower()

def yf_symbol(sym):                     # Alpaca 'BRK.B' -> yfinance 'BRK-B'
    return sym.replace(".", "-")

def round_px(p):                        # Alpaca rejects sub-penny prices >= $1
    return round(p, 2) if p >= 1 else round(p, 4)

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def post(lines):
    """Post text to the alerts channel from any thread (split into <2000-char messages)."""
    chunks, cur = [], ""
    for ln in ([lines] if isinstance(lines, str) else lines):
        ln = ln[:1900]
        if cur and len(cur) + len(ln) + 1 > 1900:
            chunks.append(cur); cur = ""
        cur = f"{cur}\n{ln}" if cur else ln
    if cur:
        chunks.append(cur)
    if bot_loop is None or not chunks:
        return
    try:
        asyncio.run_coroutine_threadsafe(send_posts([(CHANNEL_ID, c, None) for c in chunks]),
                                         bot_loop).result(timeout=60)
    except Exception as e:
        print(f"[trade] discord post error: {e!r}")

def latest_price(sym):
    """Latest trade from Alpaca (IEX feed works on the free plan); yfinance as fallback."""
    if data_client is not None:
        try:
            t = data_client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym, feed=DataFeed.IEX))
            p = fnum(t[sym].price)
            if p:
                return p
        except Exception as e:
            print(f"[trade] Alpaca price for {sym} failed ({e!r}), using yfinance")
    return price(yf_symbol(sym))

# ---- Alpaca-only prices: used for every order price (never yfinance) ----
def _feed(session):
    return DataFeed.OVERNIGHT if session == "overnight" else DataFeed.IEX

def alpaca_last_trade(sym, session=None):
    if data_client is None:
        return None
    try:
        t = data_client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym, feed=_feed(session)))
        return fnum(t[sym].price) or None
    except Exception as e:
        print(f"[trade] Alpaca last trade for {sym} failed: {e!r}")
        return None

def alpaca_quote(sym, session=None):
    """(bid, ask) from Alpaca's latest quote; None for a missing side."""
    if data_client is None:
        return None, None
    try:
        qt = data_client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=sym, feed=_feed(session)))[sym]
        bid, ask = fnum(qt.bid_price), fnum(qt.ask_price)
        return (bid if bid and bid > 0 else None), (ask if ask and ask > 0 else None)
    except Exception as e:
        print(f"[trade] Alpaca quote for {sym} failed: {e!r}")
        return None, None

def ext_session_now(clock):
    """The current extended session if extended-hours trading is allowed in it right now, else None."""
    if not EXTENDED_HOURS_TRADING or clock is None or is_open_now(clock):
        return None
    s = trading_session()
    return s if s in EXT_SESSIONS else None

def account_snapshot():
    a = alpaca.get_account()
    cash = fnum(a.cash) or 0.0
    nmbp = fnum(getattr(a, "non_marginable_buying_power", None))
    equity, last_eq = fnum(a.equity) or 0.0, fnum(a.last_equity) or 0.0
    return {"cash": cash,
            "available": min(cash, nmbp) if nmbp is not None else cash,      # no margin: cash only
            "equity": equity, "day_pl": equity - last_eq,
            "blocked": bool(getattr(a, "trading_blocked", False) or getattr(a, "account_blocked", False)),
            "positions": [{"symbol": p.symbol, "qty": fnum(p.qty) or 0, "entry": fnum(p.avg_entry_price) or 0,
                           "price": fnum(p.current_price) or 0, "upl": fnum(p.unrealized_pl) or 0,
                           "uplpc": (fnum(p.unrealized_plpc) or 0) * 100} for p in alpaca.get_all_positions()]}

def open_trade_rows():
    return q(f"SELECT ticker, strategy FROM trades WHERE status IN {OPEN_STATUSES}")

def halted_today():
    return setting("halted_day") == et_today().isoformat()

def check_daily_loss(snap):
    """Once today's account P&L reaches -MAX_DAILY_LOSS_USD, no new trades for the rest of the day."""
    if not halted_today() and snap["day_pl"] <= -MAX_DAILY_LOSS_USD:
        set_setting("halted_day", et_today().isoformat())
        msg = (f"🛑 Daily loss limit hit (today {snap['day_pl']:+,.2f} USD, limit -{MAX_DAILY_LOSS_USD:,.0f}). "
               "No new trades until the next trading day; open positions keep their exits.")
        print(f"[trade] {msg}")
        post(msg)
    return halted_today()

def trading_state():
    if not TRADING_ENABLED:
        return "disabled (TRADING_ENABLED=false)"
    if alpaca is None:
        return "unavailable (Alpaca not configured)"
    if setting("paused") == "1":
        return "paused (/resume to allow new trades)"
    if halted_today():
        return "halted for today (daily loss limit)"
    return "on"

def enforce_limits(strategy, sym, usd, snap):
    """Hard limits the LLM can't override. Returns (usd_cap, None, fractionable) or (0, reason, False).
    The caller turns usd_cap into shares at its order price."""
    state = trading_state()
    if state != "on":
        return 0, f"trading {state}", False
    if snap["blocked"]:
        return 0, "Alpaca account is blocked from trading", False
    if check_daily_loss(snap):
        return 0, "daily loss limit reached", False
    held = {p["symbol"] for p in snap["positions"]}
    rows = open_trade_rows()
    mine = {t for t, _ in rows}
    if sym in held or sym in mine:
        return 0, f"already holding/buying {sym} (max one position per ticker)", False
    if _open_orders(sym):
        return 0, f"there is already an open order for {sym}", False
    if len(held | mine) >= MAX_OPEN_POSITIONS:
        return 0, f"max open positions ({MAX_OPEN_POSITIONS}) reached", False
    if strategy == "pre_earnings" and sum(s == "pre_earnings" for _, s in rows) >= MAX_PRE_EARNINGS_POSITIONS:
        return 0, f"max {MAX_PRE_EARNINGS_POSITIONS} pre-earnings positions reached", False
    asset = alpaca.get_asset(sym)
    if ev(asset.asset_class) != "us_equity" or not asset.tradable:      # stocks only: no options/crypto
        return 0, f"{sym} is not a tradable US stock", False
    usd = min(usd or 0, MAX_USD_PER_TRADE, snap["available"])            # cash only: no margin
    if usd < 1:
        return 0, "no cash available (cash only, no margin)", False
    return usd, None, bool(getattr(asset, "fractionable", False))

def _open_orders(sym):
    return alpaca.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym]))

def _submit_ext(sym, qty, side, limit):
    """Extended-hours order: Alpaca requires LIMIT + time_in_force=day + extended_hours=True."""
    return alpaca.submit_order(order_data=LimitOrderRequest(
        symbol=sym, qty=qty, side=side, time_in_force=TimeInForce.DAY, limit_price=limit, extended_hours=True))

def normalize_decision(d):
    return {"action": "buy" if str(d.get("action", "")).strip().lower() == "buy" else "skip",
            "usd": max(0.0, to_float(d.get("usd"))),
            "tp": clamp(to_float(d.get("take_profit_pct")) or 5.0, *TP_RANGE),
            "sl": clamp(to_float(d.get("stop_loss_pct")) or 3.0, *SL_RANGE),
            "days": int(clamp(round(to_float(d.get("max_hold_days")) or 3), *HOLD_RANGE)),
            "exit_source": "structure" if str(d.get("exit_source", "")).strip().lower() == "structure" else "own",
            "reason": str(d.get("reason") or "").strip()[:500] or "(no reason given)"}

def ask_trade(strategy, sym, px, context, snap, extra=""):
    pos = "\n".join(f"  {p['symbol']}: {p['qty']:g} sh, entry {p['entry']:.2f}, now {p['price']:.2f} "
                    f"({p['uplpc']:+.1f}%)" for p in snap["positions"]) or "  none"
    user = (f"STRATEGY: {strategy}\nTICKER: {sym}\nCURRENT PRICE: {px:.2f}\n\n{context[:7000]}\n\n"
            + (f"{extra[:5000]}\n\n" if extra else "") +
            f"ACCOUNT: ${snap['available']:,.2f} cash available (no margin), equity ${snap['equity']:,.2f}, "
            f"today's P&L {snap['day_pl']:+,.2f} USD\nOPEN POSITIONS:\n{pos}")
    out = chat([{"role": "system", "content": TRADE_PROMPT}, {"role": "user", "content": user[:14000]}], 4096)
    d = extract_json(out, keys=("action",))
    if not d:
        raise ValueError("LLM returned no usable trade JSON")
    return normalize_decision(d)

# ---- day-trader-skill helpers (vendor/day_trader, MIT) ----
_dt_lock = threading.Lock()
_chart_cache, _facts_cache = {}, {}
tm_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="timemachine")   # CPU-heavy: at most 2 at once

def dt_sessions(sym):
    """Full regular sessions (78 five-minute bars each) before today, oldest first, from Yahoo's 60-day
    5-min chart (timemachine.py fetch + parse). Cached 10 min per ticker; shared by the structure exits and
    the Time Machine. Analysis only — never used for order prices."""
    with _dt_lock:
        hit = _chart_cache.get(sym)
        if hit and time.time() - hit[0] < 600:
            return hit[1]
    now_utc = datetime.fromtimestamp(time.time(), timezone.utc).replace(tzinfo=None)
    _, bars, _ = dt_tm.parse_bars(dt_tm.chart_result(dt_tm.fetch_chart(sym), sym), now_utc)
    sessions, _ = dt_tm.full_sessions(dt_tm.split_sessions(bars), et_today().isoformat())
    with _dt_lock:
        for k in [k for k, v in _chart_cache.items() if time.time() - v[0] >= 600]:
            del _chart_cache[k]
        _chart_cache[sym] = (time.time(), sessions)
    return sessions

def structure_exit(sym, px):
    """exit.py's ATR stop + R-multiple target on DAILY bars (multi-day holds): stop = px - EXIT_ATR_MULT x
    ATR(14), target = px + EXIT_TARGET_R x risk. Raises if there's too little data."""
    daily = [{"h": max(b["h"] for b in D), "l": min(b["l"] for b in D), "c": D[-1]["c"]} for _, D in dt_sessions(sym)]
    if len(daily) < dt_exit.ATR_BARS + 1:
        raise ValueError(f"only {len(daily)} full sessions, need {dt_exit.ATR_BARS + 1} for a daily ATR")
    atr, n = dt_exit.atr_of(daily)
    c = dt_exit.compute(px, "atr", dt_exit.D(EXIT_ATR_MULT), "r", dt_exit.D(EXIT_TARGET_R), atr=atr, atr_bars=n)
    stop, target = float(c["stop"]), float(c["target"])
    return {"stop": stop, "target": target, "atr": atr, "sl_pct": (px - stop) / px * 100,
            "tp_pct": (target - px) / px * 100,
            "label": f"{EXIT_ATR_MULT:g} x daily ATR({n}) stop, {EXIT_TARGET_R:g}R target"}

def _session_hours(d, cal):
    """(open_ts, close_ts) for day d: Alpaca's calendar when it covers d, otherwise weekdays 9:30-16:00
    (only to lay out simulated bars beyond the calendar's range — never for orders)."""
    if cal and min(cal) <= d <= max(cal):
        return cal.get(d)
    if d.weekday() >= 5:
        return None
    return (datetime.combine(d, _FALLBACK_OPEN, ET).timestamp(), datetime.combine(d, _FALLBACK_CLOSE, ET).timestamp())

def tm_schedule(start_ts, days):
    """The 5-min bar slots a hold covers, per session: [(first_slot, last_slot, gap)]. gap = the session opens
    after the entry, so its first bar comes from the overnight-gap pool. Ends where manage_exits() sells:
    entry + days x 24h, or the next open if that falls while the market is closed."""
    cal = trading_calendar() or {}
    end_ts = start_ts + days * 86400
    d = datetime.fromtimestamp(start_ts, ET).date()
    segs = []
    for _ in range(days + 21):
        hours = _session_hours(d, cal)
        d += timedelta(days=1)
        if not hours or hours[1] <= start_ts:
            continue
        o, c = hours
        nbars = max(1, min(dt_tm.SESSION_BARS, round((c - o) / 300)))
        gap = start_ts <= o
        if end_ts <= o:                               # max hold ends while closed: out at this open
            segs.append((0, 0, True))
            break
        first = 0 if gap else int((start_ts - o) // 300)
        last = nbars - 1 if end_ts >= c else int((end_ts - o) // 300)
        segs.append((first, min(last, nbars - 1), gap))
        if end_ts < c:
            break
    return segs

def tm_simulate(pool, gaps, segs, entry, stop, target, deadline, replays=TM_REPLAYS, seed=TM_SEED, window=TM_WINDOW):
    """timemachine.py's replay rule, chained over sessions: each bar is a past bar from the same time of day
    (+-window slots) scaled to the current price; the stop is checked before the target in every bar (a bar
    touching both counts as the stop). A new session starts with a past overnight gap + opening bar.
    Stops early (>= TM_MIN_REPLAYS) at the deadline. Returns ({target, stop, neither}, replays done)."""
    rng = random.Random(seed)
    choice, randint, top = rng.choice, rng.randint, dt_tm.SESSION_BARS - 1
    cnt = {"target": 0, "stop": 0, "neither": 0}
    n = 0
    while n < replays:
        if n >= TM_MIN_REPLAYS and n % 100 == 0 and time.monotonic() > deadline:
            break
        p, out = entry, "neither"
        for first, last, gap in segs:
            i = first
            if gap:
                _, h, l, c = choice(gaps)
                if p * l <= stop:
                    out = "stop"; break
                if p * h >= target:
                    out = "target"; break
                p *= c
                i = 1
            for j in range(i, last + 1):
                _, h, l, c = choice(pool[min(top, max(1, j + randint(-window, window)))])
                if p * l <= stop:
                    out = "stop"; break
                if p * h >= target:
                    out = "target"; break
                p *= c
            if out != "neither":
                break
        cnt[out] += 1
        n += 1
    return cnt, n

def time_machine(sym, entry, tp_pct, sl_pct, days, start_ts=None):
    """Odds that the take-profit or the stop-loss is hit first within the max hold, from the stock's own
    last ~60 days of 5-min bars. Capped at TM_MAX_SECONDS including the data fetch."""
    t0 = time.monotonic()
    start_ts = time.time() if start_ts is None else start_ts
    sessions = dt_sessions(sym)
    if len(sessions) < dt_tm.MIN_SESSIONS:
        raise dt_tm.TMError(f"only {len(sessions)} full sessions of {sym} in the data, need {dt_tm.MIN_SESSIONS}")
    pool = dt_tm.build_pool(sessions)
    gaps = [(B[0]["o"] / A[-1]["c"], B[0]["h"] / A[-1]["c"], B[0]["l"] / A[-1]["c"], B[0]["c"] / A[-1]["c"])
            for (_, A), (_, B) in zip(sessions, sessions[1:])]
    segs = tm_schedule(start_ts, days)
    if not segs:
        raise dt_tm.TMError("no trading sessions found for the hold period")
    cnt, n = tm_simulate(pool, gaps, segs, entry, entry * (1 - sl_pct / 100), entry * (1 + tp_pct / 100),
                         t0 + TM_MAX_SECONDS)
    pt, ps, pn = cnt["target"] / n, cnt["stop"] / n, cnt["neither"] / n
    return {"p_target_first": round(pt, 4), "p_stop_first": round(ps, 4), "p_neither": round(pn, 4),
            "edge": round(pt - ps, 4), "replays": n, "sessions": len(sessions),
            "bars": sum(last - first + 1 for first, last, _ in segs), "secs": round(time.monotonic() - t0, 1)}

def run_time_machine(sym, px, dec):
    """Time Machine in its own small thread pool, with a hard timeout. Never raises: on failure the result
    only carries a note (and the trade is not blocked)."""
    try:
        r = tm_pool.submit(time_machine, sym, px, dec["tp"], dec["sl"], dec["days"]).result(timeout=TM_MAX_SECONDS + 45)
        r["note"] = (f"{r['replays']:,} replays x {r['bars']} bars from {r['sessions']} sessions in {r['secs']}s"
                     + ("" if r["replays"] >= TM_REPLAYS else f" (capped by TM_MAX_SECONDS={TM_MAX_SECONDS:g})"))
        print(f"[tm] {sym} TP +{dec['tp']:g}% SL -{dec['sl']:g}% {dec['days']}d: target first "
              f"{r['p_target_first']:.1%}, stop first {r['p_stop_first']:.1%}, neither {r['p_neither']:.1%} "
              f"(edge {r['edge']:+.3f}; {r['note']})")
        return r
    except FutureTimeout:
        note = f"timed out after {TM_MAX_SECONDS + 45:g}s"
    except Exception as e:
        note = f"unavailable: {e}"
    print(f"[tm] {sym}: {note}"[:300])
    return {"note": note[:300]}

def tm_gate_reason(dec):
    """With TM_GATE on: why the Time Machine blocks this buy, else None. Shadow mode / no odds -> None."""
    tm = dec.get("tm") or {}
    if not TM_GATE or tm.get("edge") is None or tm["edge"] >= TM_MIN_EDGE:
        return None
    return (f"Time Machine edge {tm['edge']:+.2f} < TM_MIN_EDGE {TM_MIN_EDGE:g} (target first "
            f"{tm['p_target_first']:.0%}, stop first {tm['p_stop_first']:.0%})")

def tm_line(pt, ps, pn, edge, n, note):
    mode = f"gate ≥ {TM_MIN_EDGE:+.2f}" if TM_GATE else "shadow"
    if edge is None:
        return f"🕰️ Time Machine ({mode}): {note or 'not run'}"
    return (f"🕰️ Time Machine ({mode}, {n or 0:,} replays): target first {pt:.0%} · stop first {ps:.0%} · "
            f"neither {pn:.0%} · edge {edge:+.2f}")

def decision_extras(did):
    """Discord lines for a decision: exit source + Time Machine odds."""
    rows = q("SELECT exit_source, struct_tp_pct, struct_sl_pct, p_target_first, p_stop_first, p_neither, tm_edge, "
             "tm_replays, tm_note FROM decisions WHERE id=?", (did,))
    if not rows:
        return ""
    src, stp, ssl, *tm = rows[0]
    ex = (f"📐 exits: structure-based ({EXIT_ATR_MULT:g}×ATR stop, {EXIT_TARGET_R:g}R)" if src == "structure" else
          "📐 exits: LLM's own" + (f" (structure suggestion was +{stp:.1f}% / −{ssl:.1f}%)" if stp else ""))
    return f"\n{ex}\n{tm_line(*tm)}"

class _SecFetcher(dt_facts.Fetcher):
    """facts.py's fetcher, but every request goes through bot.py's SEC_USER_AGENT + shared SEC rate limiter."""
    def __init__(self):
        super().__init__(ua=SEC_UA)

    def json(self, url, name=None):
        try:
            r = sec_get(url, timeout=60)
        except requests.RequestException as e:
            raise dt_facts.FactsError(f"could not reach {url}: {e}")
        if r.status_code == 404:
            raise dt_facts.FactsError(f"SEC has no data at {url}")
        if r.status_code != 200:
            raise dt_facts.FactsError(f"HTTP {r.status_code} for {url}")
        return r.json()

def earnings_facts(sym):
    """facts.py report: last 8 quarters of revenue / margins / net income / diluted EPS with year-on-year
    growth, TTM, and the latest 10-Q/10-K and earnings 8-K. Cached per ticker for the day (successes only)."""
    key = (sym, et_today().isoformat())
    with _dt_lock:
        if key in _facts_cache:
            return _facts_cache[key]
    cmap = cik_map()
    if not cmap:
        return "(SEC facts unavailable: the ticker -> CIK map couldn't be loaded)"
    cik = next((c for c, t in cmap.items() if str(t).upper().replace("-", ".") == sym), None)
    if cik is None:
        return f"(no SEC CIK for {sym} — foreign filer or ETF?)"
    try:
        f, cik10 = _SecFetcher(), str(cik).zfill(10)
        result = dt_facts.analyse(f.json(dt_facts.FACTS_URL % cik10), quarters=8)
        filings = dt_facts.latest_filings(f.json(dt_facts.SUBMISSIONS_URL % cik10), cik10, f)
        text = dt_facts.render(sym, result, filings).strip()[:4000]
    except Exception as e:
        print(f"[facts] {sym}: {e!r}"[:300])
        return f"(SEC facts unavailable for {sym}: {e})"[:300]
    with _dt_lock:
        for k in [k for k in _facts_cache if k[1] != key[1]]:
            del _facts_cache[k]
        _facts_cache[key] = text
    return text

def decide(strategy, sym, px, ctx, snap, earnings=False):
    """LLM trade decision plus the day-trader extras: SEC earnings facts (earnings strategies), the
    structure-based exit suggestion next to the LLM's own levels, then — for a buy — the Time Machine
    odds for the final TP/SL/max-hold. Returns the normalized decision with 'struct' and 'tm'."""
    extra, struct = [], None
    try:
        struct = structure_exit(sym, px)
        extra.append(f"STRUCTURE-BASED EXIT SUGGESTION ({struct['label']}; daily ATR {struct['atr']:.2f} = "
                     f"{struct['atr'] / px * 100:.1f}% of price): stop {struct['stop']:.2f} "
                     f"(-{struct['sl_pct']:.1f}%), target {struct['target']:.2f} (+{struct['tp_pct']:.1f}%).")
    except Exception as e:
        print(f"[trade] {sym}: no structure exit ({e})"[:300])
        extra.append('STRUCTURE-BASED EXIT SUGGESTION: unavailable — use your own levels ("exit_source": "own").')
    if earnings:
        extra.append("SEC REPORTED NUMBERS (XBRL company facts; the newest quarter may not be in XBRL yet):\n"
                     + earnings_facts(sym))
    dec = ask_trade(strategy, sym, px, ctx, snap, "\n\n".join(extra))
    dec["struct"] = struct
    if dec["exit_source"] == "structure":
        if struct:
            dec["tp"] = round(clamp(struct["tp_pct"], *TP_RANGE), 2)
            dec["sl"] = round(clamp(struct["sl_pct"], *SL_RANGE), 2)
        else:
            dec["exit_source"] = "own"
    if dec["action"] == "buy":
        dec["tm"] = run_time_machine(sym, px, dec)
    return dec

def log_decision(strategy, ticker, status, note=None, dec=None, px=None, alert_id=None, item_id=None,
                 execute_after=None):
    d = dec or {}
    st, tm = d.get("struct") or {}, d.get("tm") or {}
    did = q_insert("INSERT INTO decisions (ts,strategy,ticker,alert_id,item_id,action,usd,take_profit_pct,"
                   "stop_loss_pct,max_hold_days,reason,price,status,note,execute_after,exit_source,struct_tp_pct,"
                   "struct_sl_pct,p_target_first,p_stop_first,p_neither,tm_edge,tm_replays,tm_note) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (time.time(), strategy, ticker, alert_id, item_id, d.get("action"), d.get("usd"), d.get("tp"),
                    d.get("sl"), d.get("days"), d.get("reason"), px, status, note, execute_after,
                    d.get("exit_source"), st.get("tp_pct"), st.get("sl_pct"), tm.get("p_target_first"),
                    tm.get("p_stop_first"), tm.get("p_neither"), tm.get("edge"), tm.get("replays"), tm.get("note")))
    print(f"[trade] decision #{did} {strategy:<13} {ticker:<6} {status}: {note or d.get('reason') or ''}"[:220])
    return did

def finish_decision(did, status, note=None):
    q("UPDATE decisions SET status=?, note=? WHERE id=?", (status, note, did), commit=True)
    print(f"[trade] decision #{did} -> {status}{': ' + note if note else ''}"[:220])

def trade_on_alert(alert_id, item_id, tic, c):
    """Pool task after a notified bullish alert: ask the LLM for a trade, then place or queue it."""
    strategy = "post_earnings" if str(c.get("earnings_beat")).lower() == "true" else "news"
    sym = tic.replace("-", ".")
    base = {"alert_id": alert_id, "item_id": item_id}
    try:
        state = trading_state()
        if state != "on":
            log_decision(strategy, sym, "skipped", note=f"trading {state}", **base); return
        clock = market_clock()
        if clock is None:
            log_decision(strategy, sym, "skipped", note="Alpaca market clock unreachable — not trading", **base)
            return
        snap = account_snapshot()
        if check_daily_loss(snap):
            log_decision(strategy, sym, "skipped", note="daily loss limit reached", **base); return
        px = latest_price(sym)
        if not px:
            log_decision(strategy, sym, "skipped", note="no price", **base); return
        row = q("SELECT text, analysis FROM items WHERE id=?", (item_id,))
        ctx = f"NEWS ITEM:\n{row[0][0]}\nNEWS CLASSIFICATION: {row[0][1]}" if row else f"NEWS: {json.dumps(c)}"
        ext = ext_session_now(clock)
        ctx += ("\nMARKET SESSION: regular hours (bracket order)" if is_open_now(clock) else
                f"\nMARKET SESSION: {ext} extended hours — a LIMIT order at the ask + {EXT_LIMIT_BUFFER_PCT:g}%; "
                "no bracket legs (the bot watches take-profit/stop-loss itself); liquidity is thinner" if ext else
                "\nMARKET SESSION: closed — the order would be sent at the next regular open")
        dec = decide(strategy, sym, px, ctx, snap, earnings=strategy == "post_earnings")
        if dec["action"] != "buy":
            log_decision(strategy, sym, "skipped", note="LLM: skip", dec=dec, px=px, **base)
            post(f"🤖 No trade on **{sym}** ({strategy}): {dec['reason']}")
            return
        why = tm_gate_reason(dec)
        if why:                           # TM_GATE on and the odds aren't good enough
            did = log_decision(strategy, sym, "skipped", note=why, dec=dec, px=px, **base)
            post(f"⏭️ Not buying **{sym}** ({strategy}): {why}\n> LLM wanted: {dec['reason']}{decision_extras(did)}")
            return
        if is_open_now(clock) or ext:     # regular hours, or an allowed extended session: place it now
            execute_decision(log_decision(strategy, sym, "approved", dec=dec, px=px, **base))
        else:                             # off-hours: decided now, executed at the next open
            did = log_decision(strategy, sym, "queued", dec=dec, px=px, execute_after=clock["next_open"], **base)
            when = datetime.fromtimestamp(clock["next_open"], ET).strftime("%a %H:%M ET")
            post(f"⏳ Queued **BUY {sym}** (~${min(dec['usd'], MAX_USD_PER_TRADE):,.0f}, {strategy}, "
                 f"TP +{dec['tp']:g}% / SL −{dec['sl']:g}% · max {dec['days']}d) for the next open ({when}):\n"
                 f"> {dec['reason']}{decision_extras(did)}")
    except Exception as e:
        print(f"[trade] {sym}: error {e!r}")
        log_decision(strategy, sym, "error", note=repr(e)[:300], **base)

def _not_buying(did, strategy, sym, status, why, announce=True):
    finish_decision(did, status, why)
    if announce and strategy != "pre_earnings":      # pre-earnings posts its own daily summary
        post(f"{'⛔' if status == 'blocked' else '⏭️'} Not buying **{sym}** ({strategy}): {why}")
    return status, why

def execute_decision(did, gap_check=False):
    """Fresh clock check + hard limits, then the order: a bracket order in regular hours, or — when
    EXTENDED_HOURS_TRADING is on and we're in an allowed session — an extended-hours limit order.
    Returns (status, note)."""
    strategy, sym, usd, tp, sl, days, reason, dpx = q(
        "SELECT strategy, ticker, usd, take_profit_pct, stop_loss_pct, max_hold_days, reason, price "
        "FROM decisions WHERE id=?", (did,))[0]
    with trade_lock:
        try:
            clock = market_clock(max_age=0)          # never send an order without a fresh clock from Alpaca
            if is_open_now(clock):
                session = "regular"
            else:                                    # pre-earnings is regular-hours only
                session = ext_session_now(clock) if strategy != "pre_earnings" else None
            if not session:
                why = "market is closed (Alpaca clock)" if clock else "Alpaca clock unreachable"
                if strategy == "pre_earnings":       # pre-earnings is never moved to the next open
                    finish_decision(did, "skipped", why)
                    return "skipped", why
                q("UPDATE decisions SET status='queued', execute_after=COALESCE(?, execute_after, ?) WHERE id=?",
                  (clock["next_open"] if clock else None, time.time(), did), commit=True)
                print(f"[trade] decision #{did} {sym}: {why} — order not sent, stays queued")
                return "queued", why
            snap = account_snapshot()
            args = (did, strategy, sym, usd, tp, sl, days, reason, dpx, gap_check, snap)
            return _buy_bracket(*args) if session == "regular" else _buy_extended(*args, session)
        except APIError as e:
            why = f"Alpaca error: {e}"
        except Exception as e:
            why = f"error: {e!r}"
        finish_decision(did, "error", why[:300])
        post(f"⚠️ Order for **{sym}** ({strategy}) failed: {why[:300]}")
        return "error", why

def _buy_bracket(did, strategy, sym, usd, tp, sl, days, reason, dpx, gap_check, snap):
    """Regular hours: market buy + take-profit limit + stop-loss (GTC), whole shares."""
    px = alpaca_last_trade(sym)                      # order prices come from Alpaca only
    if not px:
        return _not_buying(did, strategy, sym, "skipped", "no Alpaca price")
    if gap_check and dpx and px > dpx * (1 + QUEUED_MAX_GAP_PCT / 100):
        return _not_buying(did, strategy, sym, "skipped", f"price {px:.2f} is {(px / dpx - 1) * 100:+.1f}% above "
                           f"{dpx:.2f} at decision time (limit {QUEUED_MAX_GAP_PCT:g}%)")
    usd_cap, why, _ = enforce_limits(strategy, sym, usd, snap)
    if why:
        return _not_buying(did, strategy, sym, "blocked", why)
    qty = math.floor(usd_cap / px)                   # bracket orders need whole shares
    if qty < 1:
        return _not_buying(did, strategy, sym, "blocked", f"${usd_cap:,.0f} buys less than one share at {px:.2f}")
    tp_px, sl_px = round_px(px * (1 + tp / 100)), round_px(px * (1 - sl / 100))
    order = alpaca.submit_order(order_data=MarketOrderRequest(
        symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.GTC,
        order_class=OrderClass.BRACKET, take_profit=TakeProfitRequest(limit_price=tp_px),
        stop_loss=StopLossRequest(stop_price=sl_px)))
    q_insert("INSERT INTO trades (decision_id,strategy,ticker,qty,orig_qty,order_id,status,submitted_ts,tp_price,"
             "sl_price,max_hold_days,reason,session,entry_type,managed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
             (did, strategy, sym, qty, qty, str(order.id), "pending", time.time(), tp_px, sl_px, days, reason,
              "regular", "bracket", 0))
    finish_decision(did, "executed", f"bracket buy {qty} @ ~{px:.2f} (TP {tp_px}, SL {sl_px}), order {order.id}")
    post(f"🟢 **BUY {qty} {sym}** @ ~{px:.2f} (≈${qty * px:,.0f}) · strategy **{strategy}** · "
         f"TP {tp_px:.2f} (+{tp:g}%) / SL {sl_px:.2f} (−{sl:g}%) · max {days}d\n> {reason}{decision_extras(did)}")
    return "executed", f"bought {qty} @ ~{px:.2f}"

def _buy_extended(did, strategy, sym, usd, tp, sl, days, reason, dpx, gap_check, snap, session):
    """Extended hours: LIMIT buy at the Alpaca ask + EXT_LIMIT_BUFFER_PCT, day, extended_hours=True.
    No bracket legs: the bot watches take-profit/stop-loss itself. Unfilled after EXT_FILL_TIMEOUT_MIN
    -> cancelled in sync_trades()."""
    bid, ask = alpaca_quote(sym, session)
    if not ask:                                      # fallback: last trade (then the spread can't be checked)
        ask = alpaca_last_trade(sym, session)
    if not (bid and ask):
        return _not_buying(did, strategy, sym, "skipped",
                           f"no two-sided Alpaca quote in the {session} session, so the spread can't be checked")
    spread = (ask - bid) / ((ask + bid) / 2) * 100
    if spread > EXT_MAX_SPREAD_PCT:
        return _not_buying(did, strategy, sym, "skipped",
                           f"bid/ask spread {spread:.2f}% > {EXT_MAX_SPREAD_PCT:g}% ({session} session)")
    if gap_check and dpx and ask > dpx * (1 + QUEUED_MAX_GAP_PCT / 100):
        return _not_buying(did, strategy, sym, "skipped", f"ask {ask:.2f} is {(ask / dpx - 1) * 100:+.1f}% above "
                           f"{dpx:.2f} at decision time (limit {QUEUED_MAX_GAP_PCT:g}%)")
    usd_cap, why, fractionable = enforce_limits(strategy, sym, usd, snap)
    if why:
        return _not_buying(did, strategy, sym, "blocked", why)
    limit = round_px(ask * (1 + EXT_LIMIT_BUFFER_PCT / 100))
    order, qty, kind = None, None, "whole shares"
    if fractionable:
        qty = math.floor(usd_cap / limit * 1e6) / 1e6
        try:
            order, kind = _submit_ext(sym, qty, OrderSide.BUY, limit), "fractional"
        except APIError as e:
            print(f"[trade] {sym}: fractional extended-hours order rejected ({e}) — trying whole shares")
    if order is None:
        qty = max(1, math.floor(usd_cap / limit))
        budget = min(MAX_USD_PER_TRADE, snap["available"])
        if qty * limit > budget:
            return _not_buying(did, strategy, sym, "skipped",
                               f"{'fractional order rejected' if fractionable else 'not fractionable'} and "
                               f"{qty} share(s) at {limit:.2f} = ${qty * limit:,.0f} > ${budget:,.0f} budget")
        order = _submit_ext(sym, qty, OrderSide.BUY, limit)
    tp_px, sl_px = round_px(limit * (1 + tp / 100)), round_px(limit * (1 - sl / 100))   # reset from the fill
    q_insert("INSERT INTO trades (decision_id,strategy,ticker,qty,orig_qty,order_id,status,submitted_ts,tp_price,"
             "sl_price,max_hold_days,reason,session,entry_type,managed) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
             (did, strategy, sym, qty, qty, str(order.id), "pending", time.time(), tp_px, sl_px, days, reason,
              session, "ext_limit", 1))
    finish_decision(did, "executed", f"{session} limit buy {qty:g} @ {limit} ({kind}, spread {spread:.2f}%), "
                                     f"order {order.id}")
    post(f"🌙 **BUY {qty:g} {sym}** limit {limit:.2f} ({session} session, ≈${qty * limit:,.0f}) · strategy "
         f"**{strategy}** · TP +{tp:g}% / SL −{sl:g}% watched by the bot · max {days}d · cancelled if not filled "
         f"in {EXT_FILL_TIMEOUT_MIN:g} min\n> {reason}{decision_extras(did)}")
    return "executed", f"{session} limit buy {qty:g} @ {limit}"

def run_queued():
    """At the open: execute buys that were decided off-hours (within QUEUE_WINDOW_MIN of the open)."""
    now = time.time()
    for did, ea, sym in q("SELECT id, execute_after, ticker FROM decisions WHERE status='queued' "
                          "AND execute_after <= ?", (now,)):
        if now > ea + QUEUE_WINDOW_MIN * 60:
            why = f"not executed within {QUEUE_WINDOW_MIN} min of the open (bot down or error)"
            finish_decision(did, "expired", why)
            post(f"⌛ Queued buy **{sym}** expired: {why}")
            continue
        execute_decision(did, gap_check=True)

NOT_FILLED_FINAL = ("canceled", "expired", "rejected", "done_for_day")

def close_trade(tid, exit_px, exit_ts, why, exit_session=None):
    strategy, sym, qty, orig_qty, entry, entry_ts, partial, session = q(
        "SELECT strategy, ticker, qty, orig_qty, entry_price, entry_ts, partial_pnl, session FROM trades WHERE id=?",
        (tid,))[0]
    exit_px = exit_px or alpaca_last_trade(sym) or entry
    entry = entry or exit_px
    exit_ts = exit_ts or time.time()
    pnl = (exit_px - entry) * qty + (partial or 0)              # + any earlier partially filled exit
    pct = pnl / (entry * (orig_qty or qty)) * 100
    exit_session = exit_session or trading_session(exit_ts) or "regular"
    q("UPDATE trades SET status='closed', exit_ts=?, exit_price=?, exit_reason=?, pnl=?, pnl_pct=?, spy_exit=?, "
      "exit_session=? WHERE id=?", (exit_ts, exit_px, why, pnl, pct, price(BENCH), exit_session, tid), commit=True)
    held = (exit_ts - entry_ts) / 3600 if entry_ts else 0
    held_s = f"{held:.1f}h" if held < 48 else f"{held / 24:.1f}d"
    print(f"[trade] closed #{tid} {sym}: {EXIT_LABELS.get(why, why)}, {pnl:+.2f} USD ({pct:+.2f}%)")
    post(f"{'🟢' if pnl >= 0 else '🔴'} **SELL {qty:g} {sym}** @ {exit_px:.2f} — {EXIT_LABELS.get(why, why)}"
         f"{'' if exit_session == 'regular' else f' ({exit_session} session)'} · P&L **{pnl:+,.2f} USD ({pct:+.2f}%)**"
         f" · strategy **{strategy}** · entry {session or 'regular'} · held {held_s}")

def _cancel_and_get(oid):
    """Cancel an order and wait (max ~3 s) until Alpaca reports a final status. Returns the order."""
    try:
        alpaca.cancel_order_by_id(oid)
    except APIError:
        pass                              # already filled / cancelled
    o = alpaca.get_order_by_id(oid)
    for _ in range(6):
        if ev(o.status) in NOT_FILLED_FINAL + ("filled",):
            break
        time.sleep(0.5)
        o = alpaca.get_order_by_id(oid)
    return o

def _set_open(tid, sym, o, managed, note=""):
    """A buy (fully or partly) filled: open the trade; bot-watched trades get TP/SL from the real fill."""
    entry, qty = fnum(o.filled_avg_price), fnum(o.filled_qty)
    tp_px = sl_px = None
    if managed and entry:
        r = q("SELECT d.take_profit_pct, d.stop_loss_pct FROM trades t JOIN decisions d ON d.id=t.decision_id "
              "WHERE t.id=?", (tid,))
        if r and r[0][0] and r[0][1]:
            tp_px, sl_px = round_px(entry * (1 + r[0][0] / 100)), round_px(entry * (1 - r[0][1] / 100))
    q("UPDATE trades SET status='open', entry_ts=?, entry_price=?, qty=?, orig_qty=?, spy_entry=?, "
      "tp_price=COALESCE(?, tp_price), sl_price=COALESCE(?, sl_price) WHERE id=?",
      (_epoch(o.filled_at) or time.time(), entry, qty, qty, price(BENCH), tp_px, sl_px, tid), commit=True)
    print(f"[trade] filled: bought {qty:g} {sym} @ {entry:.2f} (trade #{tid}){note}")

def sync_trades():
    """Record buy fills, cancel extended-hours limit orders that didn't fill in time, record exits
    (bracket legs or bot-sent exit orders) and retry exit orders that timed out."""
    rows = q("SELECT id, ticker, order_id, status, qty, exit_order_id, entry_type, managed, submitted_ts, "
             f"exit_intent, exit_submitted_ts, exit_session, entry_price FROM trades WHERE status IN {OPEN_STATUSES}")
    if not rows:
        return
    held = {p.symbol for p in alpaca.get_all_positions()}
    timeout = EXT_FILL_TIMEOUT_MIN * 60
    now = time.time()
    for (tid, sym, oid, status, qty, exit_oid, entry_type, managed, sub_ts, intent, exit_ts0, exit_ses,
         entry) in rows:
        try:
            if status == "pending":
                o = alpaca.get_order_by_id(oid)
                timed_out = entry_type == "ext_limit" and now > (sub_ts or now) + timeout
                if timed_out and ev(o.status) not in NOT_FILLED_FINAL + ("filled",):
                    o = _cancel_and_get(oid)
                st, filled = ev(o.status), fnum(o.filled_qty) or 0
                if st == "filled":
                    _set_open(tid, sym, o, managed)
                elif st in NOT_FILLED_FINAL:
                    label = f"not filled within {EXT_FILL_TIMEOUT_MIN:g} min, cancelled" if timed_out else st
                    if filled > 0:
                        _set_open(tid, sym, o, managed, note=f" — partial fill, rest {label}")
                        post(f"🌗 Buy **{sym}**: {filled:g} shares filled, the rest was {label}.")
                    else:
                        q("UPDATE trades SET status='cancelled', exit_reason=? WHERE id=?", (f"buy {label}", tid),
                          commit=True)
                        print(f"[trade] buy order for {sym} {label} (trade #{tid})")
                        post(f"❌ Buy **{sym}** ({entry_type or 'bracket'}) {label} — no position opened.")
                continue                  # exits are checked from the next tick on
            if exit_oid:                  # an exit order the bot sent (max-hold, or bot-watched TP/SL)
                eo = alpaca.get_order_by_id(exit_oid)
                timed_out = exit_ses not in (None, "regular") and now > (exit_ts0 or now) + timeout
                if timed_out and ev(eo.status) not in NOT_FILLED_FINAL + ("filled",):
                    eo = _cancel_and_get(exit_oid)
                st, filled = ev(eo.status), fnum(eo.filled_qty) or 0
                if st == "filled":
                    close_trade(tid, fnum(eo.filled_avg_price), _epoch(eo.filled_at), intent or "max_hold", exit_ses)
                elif st in NOT_FILLED_FINAL:      # back to 'open': manage_exits() retries next tick
                    label = f"not filled within {EXT_FILL_TIMEOUT_MIN:g} min, cancelled" if timed_out else st
                    if filled > 0 and entry:
                        px = fnum(eo.filled_avg_price) or entry
                        q("UPDATE trades SET partial_pnl=COALESCE(partial_pnl,0)+?, qty=qty-? WHERE id=?",
                          ((px - entry) * filled, filled, tid), commit=True)
                    q("UPDATE trades SET status='open', exit_order_id=NULL, exit_intent=NULL, exit_session=NULL "
                      "WHERE id=?", (tid,), commit=True)
                    print(f"[trade] exit ({intent}) for {sym} {label}"
                          f"{f', {filled:g} sold' if filled else ''} — will retry")
                    post(f"⌛ Sell **{sym}** ({EXIT_LABELS.get(intent, intent)}, {exit_ses} session) {label}"
                         f"{f' after selling {filled:g}' if filled else ''} — retrying.")
                continue
            o = alpaca.get_order_by_id(oid, filter=GetOrderByIdRequest(nested=True))
            exit_o, why = None, None
            for leg in (o.legs or []):    # bracket take-profit / stop-loss legs (regular hours)
                if ev(leg.status) == "filled":
                    kind = ev(getattr(leg, "order_type", None) or getattr(leg, "type", None))
                    exit_o, why = leg, ("take_profit" if kind == "limit" else "stop_loss")
            if exit_o is not None:
                close_trade(tid, fnum(exit_o.filled_avg_price), _epoch(exit_o.filled_at), why, "regular")
            elif sym not in held:
                close_trade(tid, None, None, "external")
        except APIError as e:
            print(f"[trade] sync {sym}: Alpaca error {e}")
        except Exception as e:
            print(f"[trade] sync {sym}: {e!r}")

def manage_exits(clock):
    """Exits the bot sends itself. Max-hold for every trade. Take-profit/stop-loss for trades without
    bracket legs (entered in extended hours) and — in extended sessions — for all trades, because bracket
    legs only work in regular hours. Regular hours: market sell. Extended (enabled + allowed session):
    limit sell at the bid - EXT_LIMIT_BUFFER_PCT, retried after EXT_FILL_TIMEOUT_MIN if unfilled."""
    regular = is_open_now(clock)
    session = "regular" if regular else ext_session_now(clock)
    if not session:
        return                            # market closed, or extended hours not allowed now
    now = time.time()
    for tid, sym, entry_ts, days, managed, tp_px, sl_px, qty in q(
            "SELECT id, ticker, entry_ts, max_hold_days, managed, tp_price, sl_price, qty FROM trades "
            "WHERE status='open' AND entry_ts IS NOT NULL"):
        why = "max_hold" if now >= entry_ts + (days or 1) * 86400 else None
        if why is None and (managed or not regular):
            bid, _ = alpaca_quote(sym, session)
            ref = bid or alpaca_last_trade(sym, session)
            if ref and tp_px and ref >= tp_px:
                why = "take_profit"
            elif ref and sl_px and ref <= sl_px:
                why = "stop_loss"
        if why:
            submit_exit(tid, sym, qty, why, session)

def submit_exit(tid, sym, qty, why, session):
    with trade_lock:
        try:
            clock = market_clock(max_age=0)              # fresh clock before any order
            now_session = "regular" if is_open_now(clock) else ext_session_now(clock)
            if now_session != session:
                return                                   # session changed since the check: next tick
            for o in _open_orders(sym):                  # bracket legs reserve the shares: cancel first
                try:
                    alpaca.cancel_order_by_id(o.id)
                except APIError:
                    pass                                 # the other bracket leg is cancelled with it
            for _ in range(10):
                if not _open_orders(sym):
                    break
                time.sleep(0.5)
            q("UPDATE trades SET managed=1 WHERE id=?", (tid,), commit=True)   # no legs now: bot watches TP/SL
            if session == "regular":
                o, kind = alpaca.close_position(sym), "market sell"
            else:
                bid, _ = alpaca_quote(sym, session)
                ref = bid or alpaca_last_trade(sym, session)
                if not ref:
                    print(f"[trade] {EXIT_LABELS[why]} for {sym}: no Alpaca bid/price in the {session} session, "
                          "retrying next tick")
                    return
                lim = round_px(ref * (1 - EXT_LIMIT_BUFFER_PCT / 100))
                o, kind = _submit_ext(sym, qty, OrderSide.SELL, lim), f"limit sell {qty:g} @ {lim:.2f} ({session})"
            q("UPDATE trades SET status='closing', exit_order_id=?, exit_intent=?, exit_submitted_ts=?, "
              "exit_session=? WHERE id=?", (str(o.id), why, time.time(), session, tid), commit=True)
            print(f"[trade] {EXIT_LABELS[why]} for {sym}: {kind} sent (order {o.id})")
        except APIError as e:
            print(f"[trade] exit ({why}) for {sym} failed, retrying next tick: {e}")

# ---- pre-earnings ----
def _finnhub(path, **params):
    r = requests.get(f"https://finnhub.io/api/v1/{path}", params={**params, "token": FINNHUB_KEY}, timeout=20)
    r.raise_for_status()
    return r.json()

def earnings_calendar(start, end):
    """Reports between start and end: [{symbol, date, timing, eps_est, rev_est, source}].
    None if no data source is configured."""
    if FINNHUB_KEY:
        out = []
        for e in _finnhub("calendar/earnings", **{"from": start.isoformat(), "to": end.isoformat()}).get(
                "earningsCalendar") or []:
            sym = str(e.get("symbol") or "").upper()
            if not re.fullmatch(r"[A-Z]{1,5}", sym):
                continue                  # US common stock symbols only
            if PRE_EARNINGS_WATCHLIST and sym not in PRE_EARNINGS_WATCHLIST:
                continue
            out.append({"symbol": sym, "date": e.get("date"), "timing": str(e.get("hour") or "").lower(),
                        "eps_est": fnum(e.get("epsEstimate")), "rev_est": fnum(e.get("revenueEstimate")),
                        "source": "finnhub"})
        return out
    if PRE_EARNINGS_WATCHLIST:            # yfinance: per ticker; timing from the report time vs real hours
        cal, out = trading_calendar() or {}, []
        for sym in PRE_EARNINGS_WATCHLIST:
            try:
                df = yf.Ticker(yf_symbol(sym)).get_earnings_dates(limit=8)
            except Exception as e:
                print(f"[pre-earnings] yfinance earnings dates for {sym} failed: {e!r}"); continue
            for ts_, row in (df.iterrows() if df is not None else []):
                t = ts_.to_pydatetime()
                t = t.astimezone(ET) if t.tzinfo else t.replace(tzinfo=ET)
                if not (start <= t.date() <= end):
                    continue
                hours = cal.get(t.date())
                if not hours or t.time() == dtime(0, 0):
                    timing = "unknown"
                elif t.timestamp() < hours[0]:
                    timing = "bmo"
                elif t.timestamp() >= hours[1]:
                    timing = "amc"
                else:
                    timing = "during market hours"
                out.append({"symbol": sym, "date": t.date().isoformat(), "timing": timing,
                            "eps_est": fnum(row.get("EPS Estimate")), "rev_est": None, "source": "yfinance"})
        return out
    return None

def surprise_history(sym):
    try:
        if FINNHUB_KEY:
            return [f"{r.get('period')}: EPS {r.get('actual')} vs est {r.get('estimate')} "
                    f"(surprise {fnum(r.get('surprisePercent')) or 0:+.1f}%)" for r in _finnhub("stock/earnings", symbol=sym)[:4]]
        out = []
        for ts_, row in yf.Ticker(yf_symbol(sym)).get_earnings_dates(limit=12).iterrows():
            act = fnum(row.get("Reported EPS"))
            if act is not None:
                out.append(f"{ts_.date()}: EPS {act} vs est {fnum(row.get('EPS Estimate'))} "
                           f"(surprise {fnum(row.get('Surprise(%)')) or 0:+.1f}%)")
        return out[:4]
    except Exception as e:
        return [f"(history unavailable: {e!r})"]

def fetch_earnings():
    """Once per weekday: reports for today + the next 2 trading days, each with its buy day
    (AMC on D -> D; BMO on D -> previous trading day), from Alpaca's calendar."""
    today = et_today()
    if today.weekday() >= 5 or setting("earnings_fetched") == today.isoformat():
        return
    cal = trading_calendar()
    if not cal:
        return                            # can't time anything without Alpaca's calendar; retry next tick
    days = sorted(d for d in cal if d >= today)[:3]
    if not days:
        return
    try:
        rows = earnings_calendar(days[0], days[-1])
    except Exception as e:
        print(f"[pre-earnings] earnings calendar fetch failed, retrying next tick: {e!r}"); return
    set_setting("earnings_fetched", today.isoformat())
    if rows is None:
        print("[pre-earnings] off: set FINNHUB_KEY (whole market) or PRE_EARNINGS_WATCHLIST (yfinance)")
        return
    counts = {}
    for r in rows:
        try:
            rdate = date.fromisoformat(str(r["date"]))
        except ValueError:
            continue
        buy_day = (rdate if rdate in cal else None) if r["timing"] == "amc" else \
                  prev_trading_day(rdate) if r["timing"] == "bmo" else None
        if r["timing"] not in ("amc", "bmo"):
            status, reason = "skipped", f"report timing unknown ({r['timing'] or 'not given'})"
        elif buy_day is None:
            status, reason = "skipped", "no trading day found to buy before the report"
        elif buy_day < today:
            status, reason = "missed", "buy day already passed"
        else:
            status, reason = "pending", None
        q("INSERT OR IGNORE INTO earnings VALUES (?,?,?,?,?,?,?,?,?,?)",
          (r["symbol"], rdate.isoformat(), r["timing"], buy_day.isoformat() if buy_day else None,
           r["eps_est"], r["rev_est"], r["source"], status, reason, today.isoformat()), commit=True)
        counts[status] = counts.get(status, 0) + 1
    print(f"[pre-earnings] calendar {days[0]}..{days[-1]}: {len(rows)} report(s) {counts}")

def pre_earnings_tick():
    """Buy window = PRE_EARNINGS_MINUTES_BEFORE_CLOSE before today's real close (Alpaca calendar),
    for PRE_EARNINGS_WINDOW_MIN. Missed window -> skip. Never outside regular hours, never queued."""
    fetch_earnings()
    today = et_today()
    cal = trading_calendar()
    if not cal or today not in cal:
        return
    close_ts = cal[today][1]
    buy_ts = close_ts - PRE_EARNINGS_MINUTES_BEFORE_CLOSE * 60
    end_ts = min(buy_ts + PRE_EARNINGS_WINDOW_MIN * 60, close_ts - 60)
    now = time.time()
    if now < buy_ts:
        return
    due = q("SELECT symbol, report_date, timing, eps_estimate, revenue_estimate FROM earnings "
            "WHERE buy_day=? AND status='pending' ORDER BY COALESCE(revenue_estimate, 0) DESC", (today.isoformat(),))
    if not due:
        return
    hhmm = lambda ts: datetime.fromtimestamp(ts, ET).strftime("%H:%M")
    window = f"{hhmm(buy_ts)}–{hhmm(end_ts)} ET"

    def mark(sym, rdate, status, reason):
        q("UPDATE earnings SET status=?, reason=? WHERE symbol=? AND report_date=?",
          (status, (reason or "")[:300], sym, rdate), commit=True)

    if now > end_ts:
        for sym, rdate, *_ in due:
            mark(sym, rdate, "missed", f"missed the buy window {window}")
        msg = (f"📅 Pre-earnings: missed today's buy window ({window}) — skipped {len(due)} candidate(s): "
               + ", ".join(d[0] for d in due[:40]))
        print(f"[pre-earnings] {msg}")
        post(msg)
        return
    lines = [f"📅 **Pre-earnings check** — buy window {window}, {len(due)} candidate(s)"]
    state, clock = trading_state(), market_clock(max_age=0)
    if state != "on" or not is_open_now(clock):
        why = (f"trading {state}" if state != "on"
               else "market not open (Alpaca clock)" if clock else "Alpaca clock unreachable")
        for sym, rdate, *_ in due:
            mark(sym, rdate, "skipped", why)
        lines.append(f"Skipped all: {why}")
    else:
        evaluate, rest = due[:PRE_EARNINGS_MAX_CANDIDATES], due[PRE_EARNINGS_MAX_CANDIDATES:]
        for sym, rdate, *_ in rest:
            mark(sym, rdate, "skipped", f"not in the top {PRE_EARNINGS_MAX_CANDIDATES} by revenue estimate")
        for sym, rdate, timing, eps, rev in evaluate:
            when = f"{date.fromisoformat(rdate):%a %b %d} {'before the open' if timing == 'bmo' else 'after the close'}"
            label = f"**{sym}** (reports {when}, EPS est {eps if eps is not None else '?'})"
            try:
                if sum(s == "pre_earnings" for _, s in open_trade_rows()) >= MAX_PRE_EARNINGS_POSITIONS:
                    why = f"max {MAX_PRE_EARNINGS_POSITIONS} pre-earnings positions reached"
                    log_decision("pre_earnings", sym, "skipped", note=why)
                    mark(sym, rdate, "skipped", why)
                    lines.append(f"• {label} — skipped: {why}")
                    continue
                snap, px = account_snapshot(), latest_price(sym)
                if not px:
                    mark(sym, rdate, "skipped", "no price")
                    lines.append(f"• {label} — skipped: no price")
                    continue
                hist = surprise_history(sym) or ["none available"]
                ctx = (f"PRE-EARNINGS TRADE: you would buy now, ~{PRE_EARNINGS_MINUTES_BEFORE_CLOSE} min before "
                       f"today's close, and hold through the report.\n"
                       f"EARNINGS: {sym} reports {when}. Consensus EPS estimate: "
                       f"{eps if eps is not None else 'unknown'}. Revenue estimate: "
                       f"{f'${rev:,.0f}' if rev else 'unknown'}.\nRECENT EPS SURPRISES (newest first):\n"
                       + "\n".join(f"  {h}" for h in hist) +
                       "\nEarnings reactions are large in both directions: only buy with a real edge "
                       "(e.g. a consistent beat history); max_hold_days is usually 1-3. The structure-based exit "
                       "and the bot's odds simulation don't model the earnings gap itself.")
                dec = decide("pre_earnings", sym, px, ctx, snap, earnings=True)
                if dec["action"] != "buy":
                    log_decision("pre_earnings", sym, "skipped", note="LLM: skip", dec=dec, px=px)
                    mark(sym, rdate, "skipped", dec["reason"])
                    lines.append(f"• {label} — skip: {dec['reason']}")
                    continue
                why = tm_gate_reason(dec)
                if why:
                    did = log_decision("pre_earnings", sym, "skipped", note=why, dec=dec, px=px)
                    mark(sym, rdate, "skipped", why)
                    lines.append(f"• {label} — skipped: {why}\n  ↳ LLM wanted: {dec['reason']}")
                    continue
                did = log_decision("pre_earnings", sym, "approved", dec=dec, px=px)
                status, note = execute_decision(did)
                mark(sym, rdate, {"executed": "bought", "blocked": "blocked", "error": "error"}.get(status, "skipped"),
                     note)
                lines.append(f"• {label} — {'BUY, ' + note if status == 'executed' else status + ': ' + note}"
                             f"\n  ↳ {dec['reason']}\n  ↳ {decision_extras(did).strip().splitlines()[-1]}")
            except Exception as e:
                print(f"[pre-earnings] {sym}: error {e!r}")
                mark(sym, rdate, "error", repr(e))
                lines.append(f"• {label} — error: {e!r}"[:400])
        if rest:
            lines.append(f"Not evaluated (outside the top {PRE_EARNINGS_MAX_CANDIDATES} by revenue estimate): "
                         + ", ".join(r[0] for r in rest[:40]) + (" …" if len(rest) > 40 else ""))
    unknown = [r[0] for r in q("SELECT symbol FROM earnings WHERE fetched_day=? AND status='skipped' "
                               "AND reason LIKE 'report timing unknown%'", (today.isoformat(),))]
    if unknown:
        lines.append(f"Skipped, report timing unknown: {', '.join(unknown[:40])}" + (" …" if len(unknown) > 40 else ""))
    for ln in lines:
        print(f"[pre-earnings] {ln}")
    post(lines)

def trading_tick():
    """Runs every TRADE_LOOP_SECONDS in a thread. Each step is isolated so one failure doesn't stop the rest."""
    clock = market_clock()
    if clock is None:
        return                            # warning already logged: no trading without Alpaca's clock
    def exits():
        manage_exits(clock)               # decides itself: regular hours, or an allowed extended session
    steps = [sync_trades, lambda: check_daily_loss(account_snapshot())]
    if is_open_now(clock):
        steps.append(run_queued)
    steps += [exits, pre_earnings_tick]
    for step in steps:
        try:
            step()
        except APIError as e:
            print(f"[trade] Alpaca error in {getattr(step, '__name__', 'step')}: {e}")
        except Exception as e:
            print(f"[trade] error in {getattr(step, '__name__', 'step')}: {e!r}")

def portfolio_text():
    if alpaca is None:
        return "Alpaca isn't set up (ALPACA_KEY_ID / ALPACA_SECRET, `pip install alpaca-py`)."
    snap = account_snapshot()
    strat = {t: s + ("" if (ses or "regular") == "regular" else f" ({ses})") for t, s, ses in
             q(f"SELECT ticker, strategy, session FROM trades WHERE status IN {OPEN_STATUSES}")}
    lines = [f"{'sym':<7}{'qty':>6}{'entry':>9}{'now':>9}{'P&L $':>10}{'P&L%':>8}  strategy"]
    for p in sorted(snap["positions"], key=lambda p: p["symbol"]):
        lines.append(f"{p['symbol']:<7}{p['qty']:>6g}{p['entry']:>9.2f}{p['price']:>9.2f}{p['upl']:>+10.2f}"
                     f"{p['uplpc']:>+7.2f}%  {strat.get(p['symbol'], 'not from bot')}")
    if len(lines) == 1:
        lines.append("(no open positions)")
    foot = [f"Unrealized {sum(p['upl'] for p in snap['positions']):+,.2f} USD · cash ${snap['cash']:,.2f} · "
            f"equity ${snap['equity']:,.2f} · today {snap['day_pl']:+,.2f} USD",
            f"Trading: {trading_state()}"]
    pending = q("SELECT ticker FROM trades WHERE status='pending'")
    queued = q("SELECT ticker FROM decisions WHERE status='queued'")
    if pending:
        foot.append("Buy orders not filled yet: " + ", ".join(r[0] for r in pending))
    if queued:
        foot.append("Queued for the next open: " + ", ".join(r[0] for r in queued))
    return "```\n" + "\n".join(lines) + "\n```\n" + "\n".join(foot)

def pnl_text():
    rows = q("SELECT t.strategy, COALESCE(t.session, 'regular'), t.pnl, t.pnl_pct, t.spy_entry, t.spy_exit, "
             "d.tm_edge, COALESCE(d.exit_source, 'own') FROM trades t LEFT JOIN decisions d ON d.id = t.decision_id "
             "WHERE t.status='closed' AND t.pnl IS NOT NULL")
    open_n = q(f"SELECT COUNT(*) FROM trades WHERE status IN {OPEN_STATUSES}")[0][0]
    if not rows:
        return f"No closed paper trades yet ({open_n} open — see /portfolio)."
    by_strat, by_session, by_edge, by_exit = {}, {}, {}, {}
    edge_groups = ["TM edge < 0", "TM 0 to 0.1", "TM ≥ 0.1", "TM n/a"]
    for s, ses, pnl, pct, s0, s1, edge, xsrc in rows:
        r = (pnl, pct, (s1 / s0 - 1) * 100 if s0 and s1 else None)
        for g in (s, "ALL"):
            by_strat.setdefault(g, []).append(r)
        by_session.setdefault(ses, []).append(r)
        eg = edge_groups[3 if edge is None else 0 if edge < 0 else 1 if edge < 0.1 else 2]
        by_edge.setdefault(eg, []).append(r)
        by_exit.setdefault(f"exit {xsrc}", []).append(r)

    def table(title, groups, order):
        out = [f"{title:<14}{'n':>4}{'win%':>7}{'avg%':>8}{'total $':>11}{'vs SPY':>8}"]
        for g in sorted(groups, key=order):
            v = groups[g]
            n = len(v)
            ex = [pc - sp for _, pc, sp in v if sp is not None]
            out.append(f"{g:<14}{n:>4}{sum(p > 0 for p, _, _ in v) / n * 100:>6.0f}%"
                       f"{sum(pc for _, pc, _ in v) / n:>+7.2f}%{sum(p for p, _, _ in v):>+11,.2f}"
                       f"{(f'{sum(ex) / len(ex):+.2f}%' if ex else '-'):>8}")
        return out

    lines = (table("strategy", by_strat, lambda x: (x == "ALL", x)) + [""] +
             table("entry session", by_session,
                   lambda x: ["pre", "regular", "after", "overnight"].index(x) if x in EXT_ALL_SESSIONS + ("regular",) else 9)
             + [""] + table("Time Machine", by_edge, edge_groups.index)
             + [""] + table("exit levels", by_exit, lambda x: x))
    return ("```\n" + "\n".join(lines) + "\n```\n"
            "Closed paper trades. avg% = average return per trade; vs SPY = average return minus SPY's move "
            "over the same holding period. entry session = when the buy was placed (are extended-hours entries "
            "worth it?). Time Machine = trades grouped by the simulated edge (target-first minus stop-first odds) "
            f"at decision time — does it predict results? {open_n} trade(s) still open — see /portfolio.")

def decisions_text(n=15):
    rows = q("SELECT id, ts, strategy, ticker, status, action, take_profit_pct, stop_loss_pct, max_hold_days, "
             "exit_source, p_target_first, p_stop_first, p_neither, tm_edge, tm_note FROM decisions "
             "ORDER BY id DESC LIMIT ?", (n,))
    if not rows:
        return "No trade decisions yet."
    lines = [f"{'#':<6}{'ET time':<12}{'strategy':<14}{'sym':<7}{'status':<9} {'plan':<15}{'TM tgt/stp/nei':<16}edge"]
    for did, ts, strat, sym, status, action, tp, sl, days, xsrc, pt, ps, pn, edge, note in rows:
        plan = (f"+{tp:g}/-{sl:g}% {days}d{'S' if xsrc == 'structure' else 'O'}" if action == "buy" and tp else "-")
        if edge is not None:
            tm, e = f"{pt * 100:.0f}/{ps * 100:.0f}/{pn * 100:.0f}%", f"{edge:+.2f}"
        else:
            tm, e = ("n/a" if note else "-"), ""
        lines.append(f"{'#' + str(did):<6}{datetime.fromtimestamp(ts, ET):%m-%d %H:%M} {(strat or '')[:13]:<14}"
                     f"{(sym or '')[:6]:<7}{(status or '')[:9]:<9} {plan[:15]:<15}{tm:<16}{e}")
    mode = f"gate: skip if edge < {TM_MIN_EDGE:g}" if TM_GATE else "shadow mode: shown, never blocks"
    return ("```\n" + "\n".join(lines) + "\n```\n"
            f"plan = take-profit/stop-loss, max hold, exit levels S = structure-based (ATR) or O = the LLM's own. "
            f"TM = Time Machine odds that the target / the stop is hit first / neither within the hold; "
            f"edge = target − stop ({mode}).")

# ---------------- follow-up questions ----------------
def answer_question(item_id, question, user):
    row = q("SELECT source,title,link,ticker,text,analysis,ts FROM items WHERE id=?", (item_id,))
    if not row:
        return None
    _, _, link, tic, text, analysis, ts = row[0]
    seen_at = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ctx = (f"NEWS ITEM (seen by the bot at {seen_at}, now {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)\n"
           f"{text}\nLINK: {link}\nBOT'S INITIAL ANALYSIS: {analysis}")
    if tic:
        p = price(tic)
        a = q("SELECT p0 FROM alerts WHERE item_id=? AND p0 IS NOT NULL", (item_id,))
        if p:
            ctx += f"\nCURRENT PRICE {tic}: {p:.2f}"
            if a and a[0][0]:
                ctx += f" ({(p / a[0][0] - 1) * 100:+.2f}% since tracking started at {a[0][0]:.2f})"
    msgs = [{"role": "system", "content": ANSWER_PROMPT + "\n\n" + ctx}]
    for qq, aa in reversed(q("SELECT question, answer FROM qa WHERE item_id=? ORDER BY ts DESC LIMIT 4",
                             (item_id,))):
        msgs += [{"role": "user", "content": qq}, {"role": "assistant", "content": aa}]
    msgs.append({"role": "user", "content": question})
    ans = chat(msgs, 4096).strip()
    if ans:
        q("INSERT INTO qa VALUES (?,?,?,?,?)", (item_id, time.time(), user, question, ans), commit=True)
    return ans

class AskModal(discord.ui.Modal, title="Ask AI about this news"):
    question = discord.ui.TextInput(label="Your question", style=discord.TextStyle.paragraph,
                                    max_length=400, placeholder="e.g. How big is this deal vs. their market cap?")

    def __init__(self, item_id):
        super().__init__()
        self.item_id = item_id

    async def on_submit(self, interaction: discord.Interaction):
        await interaction.response.defer(thinking=True)
        question = self.question.value.strip()
        try:
            ans = await asyncio.to_thread(answer_question, self.item_id, question, str(interaction.user))
        except Exception as e:
            print("answer error:", e); ans = None
        if not ans:
            await interaction.followup.send("Sorry, I couldn't answer that right now — try again in a bit.")
            return
        emb = discord.Embed(description=f"**{interaction.user.display_name} asked:** {question}\n\n{ans}"[:4096],
                            color=0x5865f2)
        msg = await interaction.followup.send(embed=emb, view=AskView(), wait=True)
        q("INSERT OR REPLACE INTO msgmap VALUES (?,?)", (msg.id, self.item_id), commit=True)

class AskView(discord.ui.View):
    """Persistent button (survives restarts); the item is looked up by message id."""
    def __init__(self):
        super().__init__(timeout=None)

    @discord.ui.button(label="Ask AI", emoji="💬", style=discord.ButtonStyle.secondary, custom_id="ask_ai")
    async def ask(self, interaction: discord.Interaction, button: discord.ui.Button):
        row = q("SELECT item_id FROM msgmap WHERE message_id=?", (interaction.message.id,))
        if not row:
            await interaction.response.send_message("I don't have the context for this message anymore.",
                                                    ephemeral=True)
            return
        await interaction.response.send_modal(AskModal(row[0][0]))

# ---------------- reports ----------------
def _stat_line(label, group, rows):
    n = len(rows)
    hit = sum(r[0] > 0 for r in rows) / n * 100
    avg = sum(r[0] for r in rows) / n
    ex = f"{sum(r[1] for r in rows) / n:>+8.2f}%" if rows[0][1] is not None else f"{'-':>9}"
    return f"{label:<5}{group:<10}{n:>4}{hit:>7.1f}%{avg:>+8.2f}%{ex}"

def report_text():
    who_groups = (("notif", "a.notified=1"), ("all", "1=1"))
    sess_groups = (("in", "COALESCE(a.session,'regular')='regular'"),
                   ("off", "COALESCE(a.session,'regular')!='regular'"))
    lines = [f"{'chk':<5}{'group':<10}{'n':>4}{'hit%':>8}{'avg%':>9}{'vs' + BENCH:>9}"]
    for mins, label in CHECKPOINTS.items():
        for who, wcond in who_groups:
            for sess, scond in sess_groups:
                rows = q(f"SELECT c.pct, c.excess FROM checks c JOIN alerts a ON a.id=c.alert_id "
                         f"WHERE c.minutes=? AND {wcond} AND {scond}", (mins,))
                if rows:
                    lines.append(_stat_line(label, f"{who}-{sess}", rows))
    for who, wcond in who_groups:
        rows = q(f"SELECT (a.p0/a.p_prev-1)*100, NULL FROM alerts a WHERE a.session!='regular' "
                 f"AND a.p0 IS NOT NULL AND a.p_prev>0 AND {wcond}")
        if rows:
            lines.append(_stat_line("gap", f"{who}-off", rows))
    if len(lines) == 1:
        return "No checkpoints yet — wait at least 15 minutes after the first alert."
    return ("```\n" + "\n".join(lines) + "\n```\n"
            "in =alert during market hours, % from alert price · "
            "off = pre/after-hours/weekend alert, % from next open · "
            "gap = next open vs last price at alert")

def recent_text(n=10):
    rows = q("SELECT datetime(ts,'unixepoch'), ticker, confidence, event, "
             "(SELECT printf('%+.2f%%',pct) FROM checks WHERE alert_id=alerts.id AND minutes=60), "
             "(SELECT printf('%+.2f%%',pct) FROM checks WHERE alert_id=alerts.id AND minutes=1440) "
             "FROM alerts WHERE notified=1 ORDER BY ts DESC LIMIT ?", (n,))
    if not rows:
        return "No alerts yet."
    body = "\n".join(f"{r[0][5:16]} {r[1]:<6} {r[2]:.2f}  1h {r[4] or '-':>7}  1d {r[5] or '-':>7}  {(r[3] or '')[:28]}"
                     for r in rows)
    return "```\n(UTC time)  ticker conf\n" + body + "\n```"

def latency_text(days=7):
    since = time.time() - days * 86400
    arr, post, races = {}, {}, {}
    for src, lag in q("SELECT source, arrival_ts - pub_ts FROM arrivals "
                      "WHERE pub_ts IS NOT NULL AND arrival_ts > ?", (since,)):
        arr.setdefault(src, []).append(lag)
    for src, lag in q("SELECT source, posted_ts - pub_ts FROM items "
                      "WHERE pub_ts IS NOT NULL AND posted_ts IS NOT NULL AND posted_ts > ?", (since,)):
        post.setdefault(src, []).append(lag)
    # stories delivered by 2+ sources: who was first, and how far behind the others were
    for src, won, behind in q("SELECT a.source, h.first_source = a.source, a.arrival_ts - h.first_ts "
                              "FROM arrivals a JOIN headlines h ON h.id = a.story_id WHERE a.arrival_ts > ? "
                              "AND a.story_id IN (SELECT story_id FROM arrivals GROUP BY story_id "
                              "HAVING COUNT(*) > 1)", (since,)):
        r = races.setdefault(src, [0, 0, []])
        r[0] += 1
        if won:
            r[1] += 1
        else:
            r[2].append(behind)
    if not arr and not post:
        return f"No items with a publish time in the last {days} days yet."

    def p90(v):
        v = sorted(v)
        return v[max(0, math.ceil(0.9 * len(v)) - 1)]          # nearest-rank percentile

    def dur(s):
        return f"{s:.0f}s" if abs(s) < 120 else f"{s / 60:.1f}m"

    def med_p90(v):
        return (dur(statistics.median(v)), dur(p90(v))) if v else ("-", "-")

    lines = [f"{'source':<16}{'arrived':>8}{'med':>7}{'p90':>7}{'posted':>8}{'med':>7}{'p90':>7}"]
    for src in sorted(set(arr) | set(post)):
        a, p = arr.get(src, []), post.get(src, [])
        lines.append(f"{src:<16}{len(a):>8}{med_p90(a)[0]:>7}{med_p90(a)[1]:>7}"
                     f"{len(p):>8}{med_p90(p)[0]:>7}{med_p90(p)[1]:>7}")
    if races:
        lines += ["", f"{'duplicated':<16}{'stories':>8}{'first':>7}{'first%':>8}{'behind':>9}"]
        for src in sorted(races, key=lambda s: -races[s][1] / races[s][0]):
            n, won, behind = races[src]
            lines.append(f"{src:<16}{n:>8}{won:>7}{won / n * 100:>7.0f}%"
                         f"{dur(statistics.median(behind)) if behind else '-':>9}")
    return ("```\n" + "\n".join(lines) + "\n```\n"
            f"Last {days} days. arrived/posted = lag from publish time to the bot receiving / posting it "
            "(median, p90). duplicated = stories that came from 2+ sources: how often each source was "
            "first, and its median delay behind the winner when it wasn't.")

# ---------------- discord ----------------
intents = discord.Intents.default()
client = discord.Client(intents=intents, allowed_mentions=discord.AllowedMentions.none())
tree = app_commands.CommandTree(client)

@tree.command(name="report", description="Hit-rate and average % move after alerts")
async def report_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(report_text))

@tree.command(name="recent", description="Last 10 alerts with their 1h / 1d % move")
async def recent_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(recent_text))

@tree.command(name="latency", description="Per-source delay (publish -> arrival / post) and who's first (7 days)")
async def latency_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(latency_text))

async def _slow_reply(interaction, fn):
    """Defer (Alpaca calls can take > 3 s), run fn in a thread, reply with its text or the error."""
    await interaction.response.defer(thinking=True)
    try:
        text = await asyncio.to_thread(fn)
    except Exception as e:
        print(f"[trade] /{interaction.command.name if interaction.command else '?'} error: {e!r}")
        text = f"Couldn't get that right now: {e}"
    await interaction.followup.send(text[:2000])

@tree.command(name="portfolio", description="Open paper-trading positions with unrealized P&L")
async def portfolio_cmd(interaction: discord.Interaction):
    await _slow_reply(interaction, portfolio_text)

@tree.command(name="pnl", description="Realized paper-trading P&L, win rate and avg return per strategy, vs SPY")
async def pnl_cmd(interaction: discord.Interaction):
    await _slow_reply(interaction, pnl_text)

@tree.command(name="decisions", description="Last 15 trade decisions with exit levels and Time Machine odds")
async def decisions_cmd(interaction: discord.Interaction):
    await _slow_reply(interaction, decisions_text)

@tree.command(name="pause", description="Stop the bot from opening new paper trades (exits keep running)")
@app_commands.default_permissions(manage_guild=True)
async def pause_cmd(interaction: discord.Interaction):
    await asyncio.to_thread(set_setting, "paused", "1")
    print(f"[trade] paused by {interaction.user}")
    await interaction.response.send_message("⏸️ Paused: no new trades. Open positions keep their "
                                            "take-profit / stop-loss / max-hold exits. Use /resume to continue.")

@tree.command(name="resume", description="Allow the bot to open new paper trades again")
@app_commands.default_permissions(manage_guild=True)
async def resume_cmd(interaction: discord.Interaction):
    await asyncio.to_thread(set_setting, "paused", "0")
    print(f"[trade] resumed by {interaction.user}")
    await interaction.response.send_message(f"▶️ Resumed. Trading: {await asyncio.to_thread(trading_state)}")

async def send_posts(posts):
    """Send (channel_id, embed_or_text, item_id) posts. Returns [(item_id, posted_ts)] for news items."""
    sent = []
    for ch_id, p, item_id in posts:
        try:
            channel = client.get_channel(ch_id) or await client.fetch_channel(ch_id)
            if isinstance(p, discord.Embed):
                msg = await channel.send(embed=p, view=AskView() if item_id else None)
            else:
                msg = await channel.send(p)
            if item_id:
                q("INSERT OR REPLACE INTO msgmap VALUES (?,?)", (msg.id, item_id), commit=True)
                sent.append((item_id, time.time()))
        except Exception as e:
            print(f"discord send error (channel {ch_id}): {e}")
    return sent

@tasks.loop(seconds=POLL_SEC)
async def rss_poller():
    try:
        await asyncio.to_thread(poll_feeds, asyncio.get_running_loop(), RSS_SOURCES, "rss")
    except Exception as e:
        print("rss cycle error:", e)

@tasks.loop(seconds=EDGAR_POLL_SEC)
async def edgar_poller():
    try:
        await asyncio.to_thread(poll_feeds, asyncio.get_running_loop(), ["edgar_8k"], "edgar")
    except Exception as e:
        print("edgar cycle error:", e)

@tasks.loop(seconds=POLL_SEC)
async def tracker():
    try:
        posts = await asyncio.to_thread(track)
    except Exception as e:
        print("checks error:", e); return
    await send_posts(posts)               # % follow-ups (news items are posted by the workers)

@tasks.loop(seconds=TRADE_LOOP_SEC)
async def trader():
    try:
        await asyncio.to_thread(trading_tick)
    except Exception as e:
        print(f"[trade] loop error: {e!r}")

alpaca_task = None

@client.event
async def on_ready():
    global alpaca_task, bot_loop
    bot_loop = asyncio.get_running_loop()
    if not tracker.is_running():          # on_ready fires again after reconnects: start things once
        client.add_view(AskView())        # re-attach "Ask AI" buttons on old messages
        if alpaca is None:
            print("Market hours: Alpaca not configured" + ("" if HAVE_ALPACA_PY else " (pip install alpaca-py)")
                  + " — using the 9:30-16:00 ET fallback for % tracking; paper trading unavailable")
        if TRADING_ENABLED and alpaca is not None:
            trader.start()
            print(f"[trade] PAPER trading on: max ${MAX_USD_PER_TRADE:,.0f}/trade, {MAX_OPEN_POSITIONS} positions, "
                  f"daily loss limit ${MAX_DAILY_LOSS_USD:,.0f}; state: {trading_state()}")
        if TRADING_ENABLED and alpaca is not None:
            unknown = EXT_SESSIONS - set(EXT_ALL_SESSIONS)
            if unknown:
                print(f"EXTENDED_SESSIONS: unknown session(s) ignored: {sorted(unknown)} "
                      f"(valid: {', '.join(EXT_ALL_SESSIONS)})")
            print(f"[trade] extended-hours trading: " + (
                f"ON for {sorted(EXT_SESSIONS & set(EXT_ALL_SESSIONS))} (limit ±{EXT_LIMIT_BUFFER_PCT:g}%, "
                f"cancel after {EXT_FILL_TIMEOUT_MIN:g} min, max spread {EXT_MAX_SPREAD_PCT:g}%)"
                if EXTENDED_HOURS_TRADING else "off (EXTENDED_HOURS_TRADING=false)"))
            print(f"[trade] Time Machine: " + (f"GATE on (skip buys with edge < {TM_MIN_EDGE:g})" if TM_GATE
                                               else "shadow mode (recorded + shown, never blocks)")
                  + f", max {TM_MAX_SECONDS:g}s; structure exits {EXIT_ATR_MULT:g}x daily ATR / {EXIT_TARGET_R:g}R")
        elif TRADING_ENABLED:
            print("[trade] TRADING_ENABLED=true but Alpaca isn't configured — trading is off")
        else:
            print("[trade] paper trading off (TRADING_ENABLED=false)")
        tracker.start()                   # start polling even if command sync fails
        if RSS_SOURCES:
            rss_poller.start()
        if "edgar_8k" in ENABLED:
            edgar_poller.start()
        if "alpaca_benzinga" in ENABLED:
            if ALPACA_KEY_ID and ALPACA_SECRET:
                alpaca_task = asyncio.create_task(alpaca_news())
            else:
                print("[alpaca] ALPACA_KEY_ID / ALPACA_SECRET not set — skipping the Alpaca news stream")
        unknown = ENABLED - set(ALL_SOURCES)
        if unknown:
            print(f"FEEDS_ENABLED: unknown source(s) ignored: {sorted(unknown)} (valid: {', '.join(ALL_SOURCES)})")
    print(f"Logged in as {client.user}. Sources: {sorted(ENABLED & set(ALL_SOURCES))}. "
          f"RSS every {POLL_SEC}s, EDGAR every {EDGAR_POLL_SEC}s, {WORKERS} workers.")
    print("Bot is in servers:", [(g.name, g.id) for g in client.guilds])
    try:
        if GUILD_ID:
            g = discord.Object(id=int(GUILD_ID))
            tree.copy_global_to(guild=g)
            await tree.sync(guild=g)
        else:
            await tree.sync()
        print("Slash commands synced.")
    except Exception as e:
        print(f"Slash command sync FAILED: {e}\n"
              "-> DISCORD_GUILD_ID must be one of the server IDs listed above, and the bot must be "
              "invited with the 'applications.commands' scope.")

if __name__ == "__main__":
    client.run(DISCORD_TOKEN)
