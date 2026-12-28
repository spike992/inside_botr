"""
Discord stock-news LONG-TERM investing research bot.

- News sources (switch with FEEDS_ENABLED): Alpaca/Benzinga real-time WebSocket (push),
  SEC 8-K filings (own fast loop, EDGAR_POLL_SECONDS), PR Newswire + GlobeNewswire RSS (POLL_SECONDS)
- The same story from several sources is processed once: the first source to deliver it wins
- Pre-filter (no LLM call): law-firm / class-action spam, routine notices (PREFILTER_PATTERNS) and
  non-English duplicates; counts per day in the stats table (/stats, daily log line)
- Step 1 (LLM): classify every item (relevant? ticker? direction? confidence?)
- Step 2 (LLM): for bullish items (direction "up", confidence >= LT_MIN_CONF) of companies with
  market cap >= MIN_MARKET_CAP_USD and price >= MIN_PRICE, assume the short-term reaction is already
  priced in and ask: does this change the LONG-TERM value? Input: the article, yfinance fundamentals,
  1y return vs SPY and the ticker's earlier theses. Output: a thesis (view, horizon, durable, risks,
  watch-for, conviction), stored in the `theses` table
- A ticker's running conviction = recency-weighted average of its theses (LT_HALFLIFE_DAYS)
- Positive theses with conviction >= LT_POST_CONV go to DISCORD_LT_CHANNEL_ID; every other relevant
  item goes to the news channel with a TL;DR. Every post has an "Ask AI" button
- Tracking: price + SPY at the thesis (or 15 min after the next open if it came outside regular hours),
  then return vs SPY after +1 week, +1 month, +3, +6 and +12 months (daily closes from yfinance)
- Optional PAPER portfolio on Alpaca (LT_TRADING_ENABLED=true): equal-weight, fractional, regular hours
  only, no stops; weekly summary vs buy & hold SPY with the same budget
- Paper-portfolio messages (buys, fills, sells with P&L, weekly summary, order errors) go to
  DISCORD_TRADES_CHANNEL_ID (fallback: DISCORD_LT_CHANNEL_ID, then the alerts channel)
- Slash commands: /report [days] (alias /ltreport), /recent [days] [only_posted], /watchlist,
  /thesis <ticker>, /portfolio, /stats [days], /latency, /pause, /resume. theses / lt_checks / lt_trades / lt_equity
  are never pruned, so reports cover any period

Old day-trading tables (alerts, checks, decisions, trades, earnings) are kept untouched in the DB.

Run:  python bot.py
"""
import os, io, re, json, time, sqlite3, html, asyncio, threading, calendar, math, statistics
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo

import requests, feedparser, yfinance as yf
import aiohttp                                    # installed with discord.py
import discord
from discord import app_commands
from discord.ext import tasks
from openai import OpenAI
from dotenv import load_dotenv

try:                                              # pip install alpaca-py  (market clock + paper trading)
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, GetCalendarRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestTradeRequest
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
            print(f"bad regex {p!r} in *_PATTERNS ({e}), matching it as plain text")
            out.append(re.compile(re.escape(p), re.I))
    return out
ALPACA_SKIP = _compile_patterns(os.getenv("ALPACA_SKIP_PATTERNS") or DEFAULT_ALPACA_SKIP)
# Headlines skipped before the LLM for EVERY source. PREFILTER_PATTERNS (comma-separated, case-insensitive
# regexes) replaces these defaults; the log/stats reason is then the pattern itself.
DEFAULT_PREFILTER = [
    # law-firm / class-action spam
    ("law-firm", r"\bRosen\b(,? A (Leading|Top|Globally|Trusted)\b| Law)"),
    ("law-firm", r"\b(Pomerantz|Faruqi|Robbins|Kessler Topaz|Hagens Berman|Halper Sadeh|Berger Montague|"
                 r"Bragar|Levi & Korsinsky|DJS Law|Glancy|Bernstein Liebhard)\b"),
    ("law-firm", r"Investors Have Opportunity to Lead"), ("law-firm", r"Class Action"),
    ("law-firm", r"Securities Fraud"), ("law-firm", r"Investor Deadline"),
    ("law-firm", r"Investors with Substantial Losses"), ("law-firm", r"Investigat(es|ion)\b.*\bon behalf"),
    # routine notices
    ("routine", r"\bto Present at\b"), ("routine", r"\bto Participate in\b"),
    # "Conference Call" notices, but not results headlines that also mention the call
    ("routine", r"^(?!.*\b(reports|reported|posts|delivers|announces .*results)\b).*Conference Call"),
    ("routine", r"Earnings Release Date"), ("routine", r"\bto Report\b.*\bResults on\b"),
    ("routine", r"Notification of Sources of Distribution"), ("routine", r"Declares Monthly Distribution"),
    ("routine", r"Annual General Meeting"), ("routine", r"\bResults of\b.*\bMeeting\b"),
]
PREFILTER = ([(p.pattern, p) for p in _compile_patterns(os.getenv("PREFILTER_PATTERNS"))]
             if os.getenv("PREFILTER_PATTERNS") else [(lab, re.compile(p, re.I)) for lab, p in DEFAULT_PREFILTER])
try:                                              # optional: pip install langdetect (catches Latin-script
    from langdetect import DetectorFactory, detect_langs   # Spanish/French/... duplicates of English stories)
    DetectorFactory.seed = 0
    HAVE_LANGDETECT = True
except ImportError:
    HAVE_LANGDETECT = False
# rough LLM cost estimate for /stats: USD per 1M input / output tokens of MODEL (0 = not set -> tokens only)
LLM_COST_IN_PER_M = float(os.getenv("LLM_COST_IN_PER_M", "0"))
LLM_COST_OUT_PER_M = float(os.getenv("LLM_COST_OUT_PER_M", "0"))
YF_CACHE_SEC = 600                                # yfinance quote/info cache per ticker
WORKERS = int(os.getenv("WORKERS", "6"))          # items analysed in parallel
SEC_MIN_INTERVAL = 0.125                          # <= 8 req/s to sec.gov (fair-access limit is 10)
BENCH = "SPY"
MAX_TRIES = 3                                     # LLM attempts per item before giving up

ET = ZoneInfo("America/New_York")

def _env_bool(name, default="false"):
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")

# ---- long-term analysis ----
LT_CHANNEL_ID = int(os.getenv("DISCORD_LT_CHANNEL_ID") or CHANNEL_ID)      # positive long-term theses
TRADES_CHANNEL_ID = int(os.getenv("DISCORD_TRADES_CHANNEL_ID") or LT_CHANNEL_ID)   # paper-portfolio messages
LT_MIN_CONF = float(os.getenv("LT_MIN_CONF", "0.6"))        # step-1 "up" confidence needed for step 2
LT_POST_CONV = float(os.getenv("LT_POST_CONV", "0.6"))      # post positive theses with conviction >= this
MIN_MARKET_CAP_USD = float(os.getenv("MIN_MARKET_CAP_USD", "1000000000"))
MIN_PRICE = float(os.getenv("MIN_PRICE", "5"))
LT_HALFLIFE_DAYS = float(os.getenv("LT_HALFLIFE_DAYS", "90"))   # weight of a thesis halves every N days
LT_HORIZONS = {"1w": 7, "1m": 30, "3m": 91, "6m": 182, "12m": 365}   # tracking: calendar days after base
LT_BASE_DELAY_MIN = 15                            # off-hours thesis: base price 15 min after the next open
LT_TRACK_EVERY_SEC = 900                          # horizon checks (daily closes) at most every 15 min
# ---- optional long-term PAPER portfolio (rules in code, no LLM trade decisions) ----
LT_TRADING_ENABLED = _env_bool("LT_TRADING_ENABLED")
LT_BUY_CONV = float(os.getenv("LT_BUY_CONV", "0.7"))        # buy positive theses with conviction >= this
LT_SELL_CONV = 0.4                                # sell when the running conviction drops below this
LT_MAX_POSITIONS = int(os.getenv("LT_MAX_POSITIONS", "8"))
TOTAL_BUDGET_USD = float(os.getenv("TOTAL_BUDGET_USD", "200"))
LT_BUY_MAX_AGE_DAYS = 5                           # a thesis can trigger a buy for this long (regular hours)
TRADE_LOOP_SEC = int(os.getenv("TRADE_LOOP_SECONDS", "60"))        # fills / sells / buys / weekly summary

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

LT_PROMPT = """You are a skeptical long-term equity analyst. A news item was just flagged as bullish for the
stock. Assume the SHORT-TERM reaction is already priced in (pre-market / the first minutes of trading). Your only
question: does this news change the company's LONG-TERM value (3-24 months), and is that already in the price?
Use the fundamentals, the 1-year performance vs SPY and our earlier theses on this ticker (update or reverse
them if the new facts warrant it). Answer ONLY with JSON:
{"long_term_view": "positive" | "neutral" | "negative", "horizon_months": <3-24>,
 "durable": true | false, "thesis": "<2-3 sentences>",
 "priced_in_note": "<one sentence: what the market has likely already priced in>",
 "key_risks": ["<risk>", ...], "watch_for": ["<milestone that would confirm or break the thesis>", ...],
 "conviction": <0..1>}
durable = a lasting change to the business (new revenue stream, structural margin change, transformative M&A,
regulatory moat) vs a one-off (single contract, one good quarter, a financing, a partnership announcement).
Be skeptical: most news does NOT change long-term value. One-off contracts, hype press releases, "strategic
partnerships" without numbers, and small caps with weak fundamentals (losses, shrinking revenue, heavy debt)
should be neutral. A positive view needs a concrete, material, durable reason relative to the company's size,
and a valuation that does not already assume it. Conviction above 0.7 should be rare. Never invent numbers:
if a figure is not in the article or the fundamentals, don't state it."""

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
    -- ===== long-term mode (the tables above are kept for the old day-trading data) =====
    -- one row per long-term analysis. base_ts = when tracking starts (thesis time in regular hours,
    -- else 15 min after the next open); p0/spy0 = prices at base_ts (filled later for off-hours theses).
    -- trade_status: NULL (not handled by the portfolio yet) | bought | held | skipped: <why>
    CREATE TABLE IF NOT EXISTS theses (
      id INTEGER PRIMARY KEY, ts REAL, ticker TEXT, item_id INTEGER, title TEXT, link TEXT, event TEXT,
      st_confidence REAL, view TEXT, horizon_months INTEGER, durable INTEGER, thesis TEXT, priced_in TEXT,
      risks TEXT, watch_for TEXT, conviction REAL, running_conv REAL, session TEXT, base_ts REAL, p0 REAL,
      spy0 REAL, fundamentals TEXT, posted INTEGER, trade_status TEXT);
    CREATE INDEX IF NOT EXISTS theses_ticker ON theses(ticker, ts);
    -- return vs SPY per thesis and horizon (daily closes on/after base day + N days)
    CREATE TABLE IF NOT EXISTS lt_checks (
      thesis_id INTEGER, horizon TEXT, days INTEGER, day TEXT, price REAL, spy REAL, ret REAL, spy_ret REAL,
      excess REAL, measured_ts REAL, PRIMARY KEY (thesis_id, horizon));
    -- long-term paper portfolio. status: pending (buy sent) | open | closing (sell sent) | closed | cancelled
    CREATE TABLE IF NOT EXISTS lt_trades (
      id INTEGER PRIMARY KEY, thesis_id INTEGER, ticker TEXT, status TEXT, usd REAL, order_id TEXT,
      submitted_ts REAL, qty REAL, entry_ts REAL, entry_price REAL, spy_entry REAL, exit_order_id TEXT,
      exit_reason TEXT, exit_ts REAL, exit_price REAL, spy_exit REAL, pnl REAL, pnl_pct REAL);
    -- one row per ET day: portfolio value and SPY (for "value vs buy & hold SPY" over any period)
    CREATE TABLE IF NOT EXISTS lt_equity (day TEXT PRIMARY KEY, ts REAL, value REAL, spy REAL);
    -- theses, lt_checks, lt_trades and lt_equity are never deleted or pruned (full history for /report)
    -- daily counters (ET day): seen, duplicate, prefilter:<reason>, llm_calls:<purpose>, tokens_in, tokens_out
    CREATE TABLE IF NOT EXISTS stats (day TEXT, key TEXT, n REAL, PRIMARY KEY (day, key));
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
                       # theses.msg_url: Discord link of the posted thesis (for trade messages)
                       ("theses", "msg_url TEXT")):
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

def _num(x):
    try:
        v = float(x)
        return v if v == v and v != 0 else None        # NaN / 0 -> None
    except (TypeError, ValueError):
        return None

_yf_cache, _yf_lock = {}, threading.Lock()
def _yf_cached(kind, sym, fetch):
    """Per-ticker yfinance cache (YF_CACHE_SEC). Failures aren't cached."""
    key = (kind, sym)
    with _yf_lock:
        hit = _yf_cache.get(key)
        if hit and time.time() - hit[0] < YF_CACHE_SEC:
            return hit[1]
    val = fetch()
    if val:
        with _yf_lock:
            _yf_cache[key] = (time.time(), val)
    return val

def yf_info(sym):
    """yfinance Ticker.info (quote + fundamentals), cached; {} on failure."""
    def fetch():
        try:
            return yf.Ticker(sym).info or {}
        except Exception as e:
            print(f"yfinance info {sym} failed: {e!r}")
            return {}
    return _yf_cached("info", sym, fetch)

def price(sym):
    """Last price from yfinance Ticker.info (regularMarketPrice), else the last close from history();
    cached per ticker for YF_CACHE_SEC. None if unavailable."""
    def fetch():
        info = yf_info(sym)
        p = _num(info.get("regularMarketPrice")) or _num(info.get("currentPrice"))
        if p:
            return p
        try:
            h = yf.Ticker(sym).history(period="5d", auto_adjust=False)
            return _num(h["Close"].dropna().iloc[-1]) if h is not None and not h.empty else None
        except Exception:
            return None
    return _yf_cached("price", sym, fetch)

_sec_lock, _sec_next = threading.Lock(), 0.0
def _sec_request(url, timeout):
    global _sec_next
    with _sec_lock:
        wait = _sec_next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _sec_next = time.monotonic() + SEC_MIN_INTERVAL
    return requests.get(url, headers=SEC_HEADERS, timeout=timeout)

def sec_get(url, timeout=20):
    """GET from sec.gov, rate-limited across all threads, always with the SEC User-Agent.
    A read timeout is retried once after 5 s with a 30 s timeout before the error is raised."""
    try:
        return _sec_request(url, timeout)
    except requests.exceptions.ReadTimeout:
        time.sleep(5)
        return _sec_request(url, max(timeout, 30))

# ---------------- daily stats (stats table, ET day) ----------------
def bump(key, n=1):
    day = datetime.fromtimestamp(time.time(), ET).date().isoformat()
    try:
        q("INSERT INTO stats VALUES (?,?,?) ON CONFLICT(day, key) DO UPDATE SET n = n + excluded.n",
          (day, key, n), commit=True)
    except sqlite3.Error as e:
        print(f"stats error: {e!r}")

# ---------------- pre-filter (no LLM call for these) ----------------
_NON_LATIN = re.compile(r"[^\u0000-\u024F\u1E00-\u1EFF]")      # outside Latin / Latin Extended

def prefilter_reason(src, title):
    """Why a headline is skipped before the LLM, or None. Patterns first, then non-English."""
    for label, p in PREFILTER:
        if p.search(title):
            return label
    if src == "edgar_8k":                 # EDGAR titles are company names: no language check
        return None
    letters = [ch for ch in title if ch.isalpha()]
    if len(letters) >= 5 and sum(bool(_NON_LATIN.match(ch)) for ch in letters) / len(letters) > 0.5:
        return "non-english"
    if HAVE_LANGDETECT and len(title) >= 30 and len(title.split()) >= 5:
        try:
            best = detect_langs(title)[0]
            if best.lang != "en" and best.prob >= 0.95:
                return "non-english"
        except Exception:
            pass                          # langdetect raises on text without features
    return None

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

def chat(messages, max_tokens, purpose="other"):
    kw = {} if REASONING == "off" else {"reasoning_effort": REASONING}
    bump(f"llm_calls:{purpose}")
    r = llm.chat.completions.create(model=MODEL, messages=messages, max_completion_tokens=max_tokens, **kw)
    u = getattr(r, "usage", None)
    if u is not None:
        bump("tokens_in", getattr(u, "prompt_tokens", 0) or 0)
        bump("tokens_out", getattr(u, "completion_tokens", 0) or 0)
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
    out = chat([{"role": "system", "content": PROMPT}, {"role": "user", "content": text[:6000]}], 8192,
               purpose="classify")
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
        if key not in inflight and key not in fails:
            bump("seen")                  # counted once (not again for retries of a failed item)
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

    # 1) bullish with enough confidence -> step 2: does it change the LONG-TERM value?
    item_id, lt_note = None, None
    if direction == "up" and tic and conf >= LT_MIN_CONF:
        item_id = save_item(src, title, link, tic, text, c, pub_ts)
        posts, lt_note = long_term(item_id, tic, title, link, text, c, event, conf, pub_ts, src)
        if posts:
            return posts                  # posted to the long-term channel: not duplicated in the news feed

    # 2) every other relevant economy item -> news feed with TL;DR (+ the long-term verdict, if any)
    if c.get("relevant") or lt_note:
        icon, color = {"up": ("🟢", 0x2ecc71), "down": ("🔴", 0xe74c3c)}.get(direction, ("⚪", 0x95a5a6))
        head = f"{icon} {tic + ' — ' if tic else ''}{event}"
        desc = (tldr or title[:240]) + (f"\n*Long-term:* {lt_note}" if lt_note else "")
        emb = discord.Embed(title=head[:250], url=link or None, description=desc[:4000], color=color)
        emb.set_footer(text=f"{src} · {published_ago(pub_ts)} · {title[:150]}")
        if item_id is None:
            item_id = save_item(src, title, link, tic, text, c, pub_ts)
        print(f"news  {tic or '-':<6} {direction:<7} {title[:80]}")
        return [(NEWS_CHANNEL_ID, emb, item_id)]
    print(f"skip  {tic or '-':<6} irrelevant {title[:80]}")
    return []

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
        bump("duplicate")
        mark_seen(key)
        with inflight_lock:
            inflight.discard(key)
        return None
    why = prefilter_reason(src, title)
    if why:
        bump(f"prefilter:{why}")
        print(f"prefilter skip {why}  {src}: {title[:70]}")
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
        print(f"-- [{label}] checked {len(futs)} new item(s) with {MODEL}, cycle took {time.monotonic() - t0:.1f}s")

_last_prune = 0.0
def track():
    """Long-term tracking (base prices + horizon returns) and hourly cleanup of old dedup rows."""
    global _last_prune
    if time.time() - _last_prune > 3600:
        _last_prune = time.time()
        cutoff = _last_prune - 8 * 86400
        q("DELETE FROM arrivals WHERE arrival_ts < ?", (cutoff,), commit=True)
        q("DELETE FROM headlines WHERE first_ts < ?", (cutoff,), commit=True)
    log_daily_stats()
    return lt_track()

def on_alpaca_news(loop, m):
    """Called on the event loop for each Alpaca news message (T == "n")."""
    title = (m.get("headline") or "").strip()
    if m.get("id") is None or not title:
        return
    key = f"alpaca:{m['id']}"
    if is_seen(key):                      # Alpaca re-sends a story when it's updated
        return
    syms = [str(s).upper() for s in (m.get("symbols") or [])]
    bump("seen")
    # cheap pre-filter (like the RSS exchange-tag check): no LLM call for these
    if not syms:
        why = "no-symbols"
    else:
        why = next((f"alpaca /{p.pattern}/" for p in ALPACA_SKIP if p.search(title)), None)
    if why:
        mark_seen(key)                    # also ignores later updates of the same story
        bump("prefilter:" + ("no-symbols" if why == "no-symbols" else "alpaca-recap"))
        print(f"prefilter skip {why}  alpaca_benzinga: {title[:70]}")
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

# ---------------- shared helpers ----------------
trade_lock = threading.RLock()          # portfolio orders happen one at a time
bot_loop = None                         # set in on_ready; lets threads post to Discord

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

def alpaca_symbol(tic):                 # yfinance 'BRK-B' -> Alpaca 'BRK.B'
    return tic.replace("-", ".")

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def usd_short(x):
    if x is None:
        return "n/a"
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(x) >= div:
            return f"${x / div:.1f}{suf}"
    return f"${x:,.0f}"

def split_msg(text, limit=1990):
    """Split into Discord-sized messages at blank lines. A paragraph that is too long is split at lines;
    an oversized ``` code block becomes several complete code blocks."""
    out, cur = [], ""

    def add(piece):
        nonlocal cur
        if cur and len(cur) + 2 + len(piece) > limit:
            out.append(cur); cur = ""
        cur = f"{cur}\n\n{piece}" if cur else piece

    for para in text.split("\n\n"):
        if len(para) <= limit:
            add(para); continue
        lines = para.split("\n")
        fenced = len(lines) > 2 and lines[0].startswith("```") and lines[-1].strip() == "```"
        if fenced:
            lines = lines[1:-1]
        room = limit - (8 if fenced else 0)
        block = ""
        for ln in (ln[i:i + room] for ln in lines for i in range(0, max(len(ln), 1), room)):
            if block and len(block) + 1 + len(ln) > room:
                add(f"```\n{block}\n```" if fenced else block); block = ""
            block = f"{block}\n{ln}" if block else ln
        if block:
            add(f"```\n{block}\n```" if fenced else block)
    if cur:
        out.append(cur)
    return out or ["(empty)"]

_errors_posted = set()
def post_error_once(key, text):
    """Order errors go to the trades channel once per (trade, error), not on every retry tick."""
    if key not in _errors_posted:
        _errors_posted.add(key)
        post(text)

def thesis_ref(thesis_id):
    """' · [thesis](discord link)' or the article link, for trade messages."""
    r = q("SELECT msg_url, link FROM theses WHERE id=?", (thesis_id,))
    if not r:
        return ""
    url, link = r[0]
    return f" · [thesis]({url})" if url else f" · [article](<{link}>)" if link else ""

def post(text, channel=None):
    """Post text from any thread (default: the trades channel), split into Discord-sized messages."""
    if bot_loop is None or not text:
        return
    ch = channel or TRADES_CHANNEL_ID
    try:
        asyncio.run_coroutine_threadsafe(send_posts([(ch, m, None) for m in split_msg(text)]),
                                         bot_loop).result(timeout=60)
    except Exception as e:
        print(f"[lt] discord post error: {e!r}")

def latest_price(sym):
    """Latest trade from Alpaca (IEX feed works on the free plan); yfinance as fallback."""
    if data_client is not None:
        try:
            t = data_client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=sym, feed=DataFeed.IEX))
            p = fnum(t[sym].price)
            if p:
                return p
        except Exception as e:
            print(f"[lt] Alpaca price for {sym} failed ({e!r}), using yfinance")
    return price(yf_symbol(sym))

# ---------------- market data (yfinance) ----------------
def daily_bars(sym, start, end):
    """Raw (not dividend-adjusted) daily bars [start, end) as {date: (open, close)}; {} if unavailable."""
    try:
        h = yf.Ticker(yf_symbol(sym)).history(start=start.isoformat(), end=end.isoformat(), auto_adjust=False)
    except Exception as e:
        print(f"[lt] yfinance history {sym} failed: {e!r}")
        return {}
    if h is None or h.empty:
        return {}
    return {ts.date(): (fnum(r["Open"]), fnum(r["Close"])) for ts, r in h.iterrows()}

_ret1y_cache = {}
def one_year_return(sym):
    key = (sym, et_today())
    if key not in _ret1y_cache:
        end = et_today() + timedelta(days=1)
        bars = daily_bars(sym, end - timedelta(days=372), end)
        closes = [c for _, (_, c) in sorted(bars.items()) if c]
        _ret1y_cache[key] = (closes[-1] / closes[0] - 1) * 100 if len(closes) > 150 else None
    return _ret1y_cache[key]

def fundamentals(tic):
    """Snapshot from yfinance; missing fields are None."""
    info = yf_info(tic)
    g = lambda k: fnum(info.get(k))
    mcap = g("marketCap")
    if not mcap:                          # e.g. some ADRs: shares outstanding x price
        shares, px = g("sharesOutstanding"), price(tic)
        mcap = shares * px if shares and px else None
    r1, spy1 = one_year_return(tic), one_year_return(BENCH)
    return {"name": info.get("longName") or info.get("shortName"), "sector": info.get("sector"),
            "industry": info.get("industry"), "market_cap": mcap, "revenue_ttm": g("totalRevenue"),
            "revenue_growth_yoy": g("revenueGrowth"), "gross_margin": g("grossMargins"),
            "operating_margin": g("operatingMargins"), "profit_margin": g("profitMargins"),
            "free_cash_flow": g("freeCashflow"), "pe_trailing": g("trailingPE"), "pe_forward": g("forwardPE"),
            "debt_to_equity_pct": g("debtToEquity"), "week52_low": g("fiftyTwoWeekLow"),
            "week52_high": g("fiftyTwoWeekHigh"), "return_1y_pct": r1, "spy_return_1y_pct": spy1}

def fund_text(f, px):
    pct = lambda v: "n/a" if v is None else f"{v * 100:+.1f}%"
    num = lambda v, fmt="{:.1f}": "n/a" if v is None else fmt.format(v)
    rng = (f"{num(f['week52_low'], '{:.2f}')} - {num(f['week52_high'], '{:.2f}')}" +
           (f" (price is {(px / f['week52_high'] - 1) * 100:+.0f}% vs the high)" if f["week52_high"] else ""))
    vs = (f"{f['return_1y_pct']:+.1f}% vs SPY {f['spy_return_1y_pct']:+.1f}%"
          if f["return_1y_pct"] is not None and f["spy_return_1y_pct"] is not None else "n/a")
    return "\n".join([
        f"  company: {f['name'] or 'n/a'} ({f['sector'] or 'n/a'} / {f['industry'] or 'n/a'})",
        f"  market cap: {usd_short(f['market_cap'])}; revenue (ttm): {usd_short(f['revenue_ttm'])}; "
        f"revenue growth yoy: {pct(f['revenue_growth_yoy'])}",
        f"  margins: gross {pct(f['gross_margin'])}, operating {pct(f['operating_margin'])}, "
        f"net {pct(f['profit_margin'])}; free cash flow: {usd_short(f['free_cash_flow'])}",
        f"  P/E trailing {num(f['pe_trailing'])}, forward {num(f['pe_forward'])}; debt/equity "
        + ("n/a" if f["debt_to_equity_pct"] is None else f"{f['debt_to_equity_pct'] / 100:.2f}x"),
        f"  52-week range: {rng}",
        f"  1-year return: {vs}"])

# ---------------- long-term analysis (step 2) ----------------
def normalize_thesis(d):
    view = str(d.get("long_term_view") or "").strip().lower()
    view = view if view in ("positive", "neutral", "negative") else "neutral"

    def lst(x):
        x = [x] if isinstance(x, str) else (x if isinstance(x, list) else [])
        return [str(i).strip()[:200] for i in x if str(i).strip()][:5]

    dur = d.get("durable")
    return {"view": view,
            "horizon": int(clamp(round(to_float(d.get("horizon_months")) or 12), 3, 24)),
            "durable": dur is True or str(dur).strip().lower() == "true",
            "thesis": str(d.get("thesis") or "").strip()[:900] or "(no thesis given)",
            "priced_in": str(d.get("priced_in_note") or "").strip()[:400] or "(not given)",
            "risks": lst(d.get("key_risks")), "watch": lst(d.get("watch_for")),
            "conviction": clamp(to_float(d.get("conviction")), 0.0, 1.0)}

def thesis_score(view, conv):
    """A thesis' contribution to the running conviction: positive = its conviction, neutral = 0.3,
    negative = 0 (so neutral news slowly dilutes and negative news pulls the running number down)."""
    return (conv or 0.0) if view == "positive" else 0.3 if view == "neutral" else 0.0

def running_conviction(tic, at=None):
    """Recency-weighted average of the ticker's thesis scores (weight halves every LT_HALFLIFE_DAYS)."""
    at = at or time.time()
    num = den = 0.0
    for ts, view, conv in q("SELECT ts, view, conviction FROM theses WHERE ticker=? AND ts<=?", (tic, at)):
        w = 0.5 ** (max(0.0, at - ts) / 86400 / LT_HALFLIFE_DAYS)
        num += w * thesis_score(view, conv)
        den += w
    return num / den if den else None

def long_term(item_id, tic, title, link, text, c, event, conf, pub_ts, src):
    """Worker thread. Returns (posts, note): posts = [(LT_CHANNEL_ID, embed, item_id)] for a positive
    thesis with conviction >= LT_POST_CONV, else []; note = one line for the news feed."""
    px = price(tic)
    if px is None:
        print(f"LT    {tic:<6} skipped: no price"); return [], "not analysed (no price)"
    if px < MIN_PRICE:
        print(f"LT    {tic:<6} skipped: price {px:.2f} < {MIN_PRICE:g}")
        return [], f"not analysed (price ${px:.2f} < ${MIN_PRICE:g})"
    f = fundamentals(tic)
    mcap = f["market_cap"]
    if not mcap or mcap < MIN_MARKET_CAP_USD:
        why = "market cap unknown" if not mcap else f"market cap {usd_short(mcap)} < {usd_short(MIN_MARKET_CAP_USD)}"
        print(f"LT    {tic:<6} skipped: {why}")
        return [], f"not analysed ({why})"
    prev = q("SELECT ts, view, conviction, horizon_months, durable, thesis FROM theses WHERE ticker=? "
             "ORDER BY ts DESC LIMIT 5", (tic,))
    prev_txt = "\n".join(f"  {datetime.fromtimestamp(ts, ET):%Y-%m-%d}: {v}, conviction {cv:.2f}, {h} months, "
                         f"{'durable' if d else 'one-off'} — {th}" for ts, v, cv, h, d, th in prev) or "  none"
    user = (f"TICKER: {tic}\nCURRENT PRICE: {px:.2f}\n\nFUNDAMENTALS (yfinance):\n{fund_text(f, px)}\n\n"
            f"OUR EARLIER THESES ON {tic} (newest first):\n{prev_txt}\n\n"
            f"STEP-1 CLASSIFICATION: {json.dumps(c)}\n\nNEWS ITEM:\n{text[:6000]}")
    d = None
    for k in range(2):
        try:
            d = extract_json(chat([{"role": "system", "content": LT_PROMPT}, {"role": "user", "content": user}],
                                  8192, purpose="long_term"), keys=("long_term_view",))
        except Exception as e:
            print(f"LT    {tic:<6} LLM error: {e!r}")
        if d:
            break
        time.sleep(3 * (k + 1))
    if not d:
        return [], "analysis failed (LLM)"
    t = normalize_thesis(d)
    now = time.time()
    session = market_session(now)
    if session == "regular":              # the reaction is assumed priced in: track from now
        base_ts, p0, spy0 = now, px, price(BENCH)
    else:                                 # off-hours: track from 15 min after the next open
        base_ts, p0, spy0 = next_open(now) + LT_BASE_DELAY_MIN * 60, None, None
    post_it = t["view"] == "positive" and t["conviction"] >= LT_POST_CONV
    tid = q_insert("INSERT INTO theses (ts,ticker,item_id,title,link,event,st_confidence,view,horizon_months,durable,"
                   "thesis,priced_in,risks,watch_for,conviction,session,base_ts,p0,spy0,fundamentals,posted) "
                   "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (now, tic, item_id, title, link, event, conf, t["view"], t["horizon"], int(t["durable"]),
                    t["thesis"], t["priced_in"], json.dumps(t["risks"]), json.dumps(t["watch"]), t["conviction"],
                    session, base_ts, p0, spy0, json.dumps(f), int(post_it)))
    rc = running_conviction(tic)
    q("UPDATE theses SET running_conv=? WHERE id=?", (rc, tid), commit=True)
    dur = "durable" if t["durable"] else "one-off"
    print(f"LT    {tic:<6} {t['view']:<8} conv {t['conviction']:.2f} running {rc:.2f} {t['horizon']}m {dur} "
          f"{'POSTED ' if post_it else ''}{title[:60]}")
    note = f"{t['view']} (conviction {t['conviction']:.2f}, {t['horizon']} months, {dur}) — {t['thesis'][:300]}"
    if not post_it:
        return [], note
    emb = discord.Embed(title=f"🌱 {tic} — long-term positive · {event}"[:256], url=link or None,
                        description=(f"**{title[:240]}**\n\n**Thesis:** {t['thesis']}\n"
                                     f"**Already priced in:** {t['priced_in']}")[:4000], color=0x27ae60)
    emb.add_field(name="Conviction", value=f"{t['conviction']:.2f} (running {rc:.2f})")
    emb.add_field(name="Horizon", value=f"{t['horizon']} months · {dur}")
    emb.add_field(name="Price", value=f"{px:.2f} · cap {usd_short(mcap)}" +
                  ("" if session == "regular" else "\ntracked from 15 min after the next open"))
    bullets = lambda xs: "\n".join(f"• {x}" for x in xs)[:1024] or "—"
    emb.add_field(name="Key risks", value=bullets(t["risks"]), inline=False)
    emb.add_field(name="Watch for", value=bullets(t["watch"]), inline=False)
    emb.set_footer(text=f"{src} · {published_ago(pub_ts)} · not investment advice")
    return [(LT_CHANNEL_ID, emb, item_id)], note

# ---------------- long-term tracking: +1w / +1m / +3m / +6m / +12m vs SPY ----------------
_last_lt_track = 0.0

def lt_track():
    """Runs every POLL_SECONDS in a thread. Returns follow-up posts for theses that were posted."""
    global _last_lt_track
    now, msgs = time.time(), []
    # 1) base prices of off-hours theses (15 min after the next open; that day's open if the bot was down)
    for tid, tic, base_ts in q("SELECT id, ticker, base_ts FROM theses WHERE (p0 IS NULL OR spy0 IS NULL) "
                               "AND base_ts <= ? AND base_ts > ?", (now, now - 10 * 86400)):
        if now - base_ts < 3600 and market_session(now) == "regular":
            p, s = price(tic), price(BENCH)
        else:
            day = datetime.fromtimestamp(base_ts, ET).date()
            p = daily_bars(tic, day, day + timedelta(days=1)).get(day, (None, None))[0]
            s = daily_bars(BENCH, day, day + timedelta(days=1)).get(day, (None, None))[0]
        if p and s:
            q("UPDATE theses SET p0=COALESCE(p0, ?), spy0=COALESCE(spy0, ?) WHERE id=?", (p, s, tid), commit=True)
    # 2) horizon returns from daily closes (at most every LT_TRACK_EVERY_SEC)
    if now - _last_lt_track < LT_TRACK_EVERY_SEC:
        return msgs
    _last_lt_track = now
    today, cache = et_today(), {}

    def close_on_or_after(sym, target):
        """First final daily close on/after target (a day before today, so the close is final)."""
        if (sym, target) not in cache:
            bars = daily_bars(sym, target, min(target + timedelta(days=10), today))
            days = sorted(d for d, (_, c) in bars.items() if c and target <= d < today)
            cache[(sym, target)] = (days[0], bars[days[0]][1]) if days else (None, None)
        return cache[(sym, target)]

    for label, days in LT_HORIZONS.items():
        rows = q("SELECT t.id, t.ticker, t.base_ts, t.p0, t.spy0, t.posted, t.conviction FROM theses t "
                 "WHERE t.p0 IS NOT NULL AND t.spy0 IS NOT NULL AND t.base_ts + ? * 86400 <= ? AND NOT EXISTS "
                 "(SELECT 1 FROM lt_checks c WHERE c.thesis_id = t.id AND c.horizon = ?)", (days, now, label))
        for tid, tic, base_ts, p0, spy0, posted, conv in rows:
            target = datetime.fromtimestamp(base_ts, ET).date() + timedelta(days=days)
            d1, p = close_on_or_after(tic, target)
            _, s = close_on_or_after(BENCH, target)
            if not (p and s):
                if today > target + timedelta(days=30):      # delisted / no data: stop retrying
                    q("INSERT OR IGNORE INTO lt_checks (thesis_id,horizon,days,measured_ts) VALUES (?,?,?,?)",
                      (tid, label, days, now), commit=True)
                continue
            ret, spy_ret = (p / p0 - 1) * 100, (s / spy0 - 1) * 100
            q("INSERT OR IGNORE INTO lt_checks VALUES (?,?,?,?,?,?,?,?,?,?)",
              (tid, label, days, d1.isoformat(), p, s, ret, spy_ret, ret - spy_ret, now), commit=True)
            if posted:
                start = datetime.fromtimestamp(base_ts, ET).strftime("%Y-%m-%d")
                msgs.append((LT_CHANNEL_ID, f"{'🟢' if ret - spy_ret > 0 else '🔴'} **{tic}** long-term thesis from "
                                            f"{start} (conviction {conv:.2f}) after **+{label}**: {ret:+.2f}% "
                                            f"(**{ret - spy_ret:+.2f}% vs {BENCH}**)", None))
    return msgs

# ---------------- long-term PAPER portfolio (Alpaca, paper=True) ----------------
LT_OPEN = "('pending','open','closing')"
NOT_FILLED_FINAL = ("canceled", "expired", "rejected", "done_for_day")

def lt_trading_state():
    if not LT_TRADING_ENABLED:
        return "disabled (LT_TRADING_ENABLED=false)"
    if alpaca is None:
        return "unavailable (Alpaca not configured)"
    if setting("paused") == "1":
        return "paused (/resume to allow new buys)"
    return "on"

def lt_open_rows():
    return q(f"SELECT id, ticker, status, usd, qty, entry_price, thesis_id, entry_ts FROM lt_trades "
             f"WHERE status IN {LT_OPEN}")

def sleeve():
    """The bot's own TOTAL_BUDGET_USD portfolio, tracked in the DB (separate from the rest of the paper account)."""
    realized = q("SELECT COALESCE(SUM(pnl), 0) FROM lt_trades WHERE status='closed'")[0][0]
    pos, cost, mkt = [], 0.0, 0.0
    for tid, sym, status, usd, qty, entry, thesis_id, entry_ts in lt_open_rows():
        if status == "pending" or not qty or not entry:
            cost += usd or 0; mkt += usd or 0
            continue
        px = latest_price(sym) or entry
        cost += qty * entry; mkt += qty * px
        pos.append({"symbol": sym, "qty": qty, "entry": entry, "price": px, "upl": (px - entry) * qty,
                    "pct": (px / entry - 1) * 100, "entry_ts": entry_ts, "thesis_id": thesis_id})
    cash = TOTAL_BUDGET_USD + realized - cost
    return {"cash": cash, "value": cash + mkt, "realized": realized, "positions": pos}

def set_trade_status(thesis_id, status):
    q("UPDATE theses SET trade_status=? WHERE id=?", (status[:200], thesis_id), commit=True)

def lt_mark_start():
    """Remember when the portfolio started and SPY's price then (for the buy & hold comparison)."""
    if setting("lt_start") is None:
        spy = price(BENCH)
        if spy:
            set_setting("lt_start", json.dumps({"ts": time.time(), "spy": spy}))

def lt_buys():
    """Regular hours only: buy recent positive theses with conviction >= LT_BUY_CONV, equal weight."""
    if lt_trading_state() != "on":
        return
    cands = q("SELECT id, ticker, conviction FROM theses WHERE view='positive' AND conviction >= ? AND ts > ? "
              "AND trade_status IS NULL ORDER BY ts", (LT_BUY_CONV, time.time() - LT_BUY_MAX_AGE_DAYS * 86400))
    for tid, tic, conv in cands:
        sym = alpaca_symbol(tic)
        rows = lt_open_rows()
        if any(r[1] == sym for r in rows):
            set_trade_status(tid, "held")         # already in the portfolio (a new thesis extends the horizon)
            continue
        rc = running_conviction(tic) or 0.0
        if rc < LT_SELL_CONV:
            set_trade_status(tid, f"skipped: running conviction {rc:.2f} < {LT_SELL_CONV}")
            continue
        if len(rows) >= LT_MAX_POSITIONS:
            set_trade_status(tid, f"skipped: portfolio full ({LT_MAX_POSITIONS} positions)")
            post(f"⏭️ Not buying **{sym}** (conviction {conv:.2f}): portfolio full ({LT_MAX_POSITIONS} positions).")
            continue
        lt_buy(tid, sym, conv, rc)

def lt_buy(tid, sym, conv, rc):
    with trade_lock:
        try:
            if not is_open_now(market_clock(max_age=0)):     # fresh clock before any order
                return                                        # stays a candidate for the next tick
            sl = sleeve()
            usd = min(sl["value"] / LT_MAX_POSITIONS, sl["cash"])
            a = alpaca.get_account()
            nmbp = fnum(getattr(a, "non_marginable_buying_power", None))
            acct = min(fnum(a.cash) or 0.0, nmbp if nmbp is not None else 1e18)   # cash only, no margin
            usd = math.floor(min(usd, acct) * 100) / 100
            if usd < 1:
                set_trade_status(tid, "skipped: no cash in the portfolio")
                post(f"⏭️ Not buying **{sym}**: no cash left in the ${TOTAL_BUDGET_USD:,.0f} portfolio.")
                return
            asset = alpaca.get_asset(sym)
            if ev(asset.asset_class) != "us_equity" or not asset.tradable:
                set_trade_status(tid, "skipped: not a tradable US stock")
                return
            px = latest_price(sym)
            if getattr(asset, "fractionable", False):
                req, size = MarketOrderRequest(symbol=sym, notional=usd, side=OrderSide.BUY,
                                               time_in_force=TimeInForce.DAY), f"${usd:,.2f}"
            else:
                n = math.floor(usd / px) if px else 0
                if n < 1:
                    set_trade_status(tid, f"skipped: not fractionable and 1 share > ${usd:,.2f}")
                    post(f"⏭️ Not buying **{sym}**: not fractionable and one share costs more than ${usd:,.2f}.")
                    return
                req, size = MarketOrderRequest(symbol=sym, qty=n, side=OrderSide.BUY,
                                               time_in_force=TimeInForce.DAY), f"{n} share(s)"
            order = alpaca.submit_order(order_data=req)
            q_insert("INSERT INTO lt_trades (thesis_id,ticker,status,usd,order_id,submitted_ts) VALUES (?,?,?,?,?,?)",
                     (tid, sym, "pending", usd, str(order.id), time.time()))
            set_trade_status(tid, "bought")
            th = q("SELECT thesis, horizon_months FROM theses WHERE id=?", (tid,))[0]
            print(f"[lt] BUY {sym} {size} (thesis #{tid}, conviction {conv:.2f}, running {rc:.2f})")
            at = f" @ ~{px:.2f}" if px else ""
            post(f"🛒 **BUY {sym}** {size} (paper market order){at} · conviction {conv:.2f} (running {rc:.2f}) · "
                 f"horizon {th[1]} months{thesis_ref(tid)}\n> {th[0][:400]}")
        except APIError as e:
            set_trade_status(tid, f"skipped: Alpaca error {e}")
            print(f"[lt] buy {sym} failed: {e}")
            post(f"⚠️ Buy **{sym}** failed (Alpaca): {str(e)[:300]}")

def lt_sells():
    """Regular hours only: sell when a negative thesis arrived after the buy, the running conviction fell
    below LT_SELL_CONV, or the horizon ended (the latest positive thesis since the buy can extend it)."""
    now = time.time()
    for trade_id, sym, status, usd, qty, entry, thesis_id, entry_ts in lt_open_rows():
        if status != "open" or not qty:
            continue
        tic = yf_symbol(sym)
        t0 = (q("SELECT ts FROM theses WHERE id=?", (thesis_id,)) or [[entry_ts or now]])[0][0]
        why = None
        if q("SELECT 1 FROM theses WHERE ticker=? AND view='negative' AND ts > ? LIMIT 1", (tic, t0)):
            why = "negative thesis"
        else:
            rc = running_conviction(tic)
            ends = [ts + h * 30.44 * 86400 for ts, h in
                    q("SELECT ts, horizon_months FROM theses WHERE ticker=? AND view='positive' AND ts >= ?", (tic, t0))]
            if rc is not None and rc < LT_SELL_CONV:
                why = f"running conviction {rc:.2f} < {LT_SELL_CONV}"
            elif ends and now >= max(ends):
                why = "horizon ended"
        if why:
            lt_sell(trade_id, sym, qty, why)

def lt_sell(trade_id, sym, qty, why):
    with trade_lock:
        try:
            if not is_open_now(market_clock(max_age=0)):
                return
            o = alpaca.submit_order(order_data=MarketOrderRequest(symbol=sym, qty=qty, side=OrderSide.SELL,
                                                                  time_in_force=TimeInForce.DAY))
            q("UPDATE lt_trades SET status='closing', exit_order_id=?, exit_reason=? WHERE id=?",
              (str(o.id), why, trade_id), commit=True)
            print(f"[lt] SELL {qty:g} {sym}: {why} (order {o.id})")
        except APIError as e:
            print(f"[lt] sell {sym} ({why}) failed, retrying next tick: {e}")
            post_error_once((trade_id, "sell", str(e)[:80]),
                            f"⚠️ Sell **{sym}** ({why}) failed (Alpaca): {str(e)[:300]} — retrying every minute")

def close_lt(trade_id, exit_px, exit_ts, why=None):
    sym, qty, entry, usd, entry_ts, spy0, reason, thesis_id = q(
        "SELECT ticker, qty, entry_price, usd, entry_ts, spy_entry, exit_reason, thesis_id FROM lt_trades WHERE id=?",
        (trade_id,))[0]
    why = why or reason or "sold"
    exit_px = exit_px or latest_price(sym) or entry
    exit_ts = exit_ts or time.time()
    pnl = (exit_px - entry) * qty
    pct = pnl / (usd or entry * qty) * 100
    spy1 = price(BENCH)
    q("UPDATE lt_trades SET status='closed', exit_ts=?, exit_price=?, exit_reason=?, spy_exit=?, pnl=?, pnl_pct=? "
      "WHERE id=?", (exit_ts, exit_px, why, spy1, pnl, pct, trade_id), commit=True)
    vs = f" · vs {BENCH} {pct - (spy1 / spy0 - 1) * 100:+.2f}%" if spy0 and spy1 else ""
    held = (exit_ts - entry_ts) / 86400 if entry_ts else 0
    print(f"[lt] closed {sym}: {why}, {pnl:+.2f} USD ({pct:+.2f}%)")
    rc = running_conviction(yf_symbol(sym))
    rc_s = f"{rc:.2f}" if rc is not None else "-"
    post(f"{'🟢' if pnl >= 0 else '🔴'} **SELL {qty:.6g} {sym}** @ {exit_px:.2f} (≈${qty * exit_px:,.2f}) — {why} · "
         f"P&L **{pnl:+,.2f} USD ({pct:+.2f}%)**{vs} · held {held:.0f} days · running conviction {rc_s}"
         f"{thesis_ref(thesis_id)}")

def lt_sync():
    """Record buy fills and sell fills; positions sold outside the bot are closed in the DB."""
    rows = q("SELECT id, ticker, status, order_id, exit_order_id FROM lt_trades WHERE status IN " + LT_OPEN)
    if not rows:
        return
    held = {p.symbol for p in alpaca.get_all_positions()}
    for trade_id, sym, status, oid, exit_oid in rows:
        try:
            if status == "pending":
                o = alpaca.get_order_by_id(oid)
                st, filled = ev(o.status), fnum(o.filled_qty) or 0
                if st == "filled" or (st in NOT_FILLED_FINAL and filled > 0):
                    entry = fnum(o.filled_avg_price)
                    q("UPDATE lt_trades SET status='open', qty=?, entry_price=?, usd=?, entry_ts=?, spy_entry=? "
                      "WHERE id=?", (filled, entry, filled * entry, _epoch(o.filled_at) or time.time(), price(BENCH),
                                     trade_id), commit=True)
                    print(f"[lt] filled: {filled:g} {sym} @ {entry:.2f}")
                    tid = q("SELECT thesis_id FROM lt_trades WHERE id=?", (trade_id,))[0][0]
                    part = "" if st == "filled" else f" — partial fill, rest {st}"
                    post(f"✅ Filled: bought **{filled:.6g} {sym}** @ {entry:.2f} (${filled * entry:,.2f}){part}"
                         f"{thesis_ref(tid)}")
                elif st in NOT_FILLED_FINAL:
                    q("UPDATE lt_trades SET status='cancelled', exit_reason=? WHERE id=?", (f"buy {st}", trade_id),
                      commit=True)
                    post(f"❌ Buy **{sym}** {st} — no position opened.")
            elif status == "closing":
                o = alpaca.get_order_by_id(exit_oid)
                st, filled = ev(o.status), fnum(o.filled_qty) or 0
                if st == "filled":
                    close_lt(trade_id, fnum(o.filled_avg_price), _epoch(o.filled_at))
                elif st in NOT_FILLED_FINAL:
                    if filled > 0:        # partly sold: book that part as its own closed row, keep the rest
                        r = q("SELECT thesis_id, qty, entry_price, entry_ts, spy_entry, exit_reason FROM lt_trades "
                              "WHERE id=?", (trade_id,))[0]
                        part = q_insert("INSERT INTO lt_trades (thesis_id,ticker,status,usd,qty,entry_price,entry_ts,"
                                        "spy_entry,exit_reason) VALUES (?,?,?,?,?,?,?,?,?)",
                                        (r[0], sym, "closing", filled * r[2], filled, r[2], r[3], r[4], r[5]))
                        close_lt(part, fnum(o.filled_avg_price), _epoch(o.filled_at))
                        q("UPDATE lt_trades SET qty=qty-?, usd=(qty-?)*entry_price WHERE id=?",
                          (filled, filled, trade_id), commit=True)
                    q("UPDATE lt_trades SET status='open', exit_order_id=NULL WHERE id=?", (trade_id,), commit=True)
                    print(f"[lt] sell {sym} {st} — retrying next tick")
            elif status == "open" and sym not in held:
                close_lt(trade_id, None, None, "closed outside the bot")
        except APIError as e:
            print(f"[lt] sync {sym}: Alpaca error {e}")
            post_error_once((trade_id, "sync", str(e)[:80]), f"⚠️ Order status for **{sym}** failed (Alpaca): "
                                                             f"{str(e)[:300]} — retrying every minute")
        except Exception as e:
            print(f"[lt] sync {sym}: {e!r}")

def lt_weekly():
    """Once a week (after Friday's close, or on the weekend if the bot was down): summary vs SPY."""
    now = datetime.fromtimestamp(time.time(), ET)
    if now.weekday() < 4 or (now.weekday() == 4 and now.time() < dtime(16, 10)):
        return
    iso = now.isocalendar()
    wk = f"{iso[0]}-W{iso[1]:02d}"
    if setting("lt_weekly") == wk:
        return
    set_setting("lt_weekly", wk)
    post(f"📊 **Weekly long-term portfolio summary** ({wk})\n" + portfolio_text())

def lt_snapshot():
    """Today's portfolio value and SPY -> lt_equity (refreshed every 15 min; the day's last one stays)."""
    if setting("lt_start") is None:
        return
    day = et_today().isoformat()
    r = q("SELECT ts FROM lt_equity WHERE day=?", (day,))
    if r and time.time() - r[0][0] < 900:
        return
    spy = price(BENCH)
    if spy:
        q("INSERT OR REPLACE INTO lt_equity VALUES (?,?,?,?)", (day, time.time(), sleeve()["value"], spy),
          commit=True)

def lt_trading_tick():
    """Runs every TRADE_LOOP_SECONDS in a thread. Each step is isolated so one failure doesn't stop the rest."""
    clock = market_clock()
    if clock is None:
        return                            # warning already logged: no orders without Alpaca's clock
    steps = [lt_mark_start, lt_sync]
    if is_open_now(clock):
        steps += [lt_sells, lt_buys]      # sells first: they free slots and cash
    steps += [lt_snapshot, lt_weekly]
    for step in steps:
        try:
            step()
        except APIError as e:
            print(f"[lt] Alpaca error in {step.__name__}: {e}")
        except Exception as e:
            print(f"[lt] error in {step.__name__}: {e!r}")

# ---------------- reports ----------------
def portfolio_text():
    if not LT_TRADING_ENABLED:
        return "The paper portfolio is off (LT_TRADING_ENABLED=false). Theses are still tracked — see /report."
    if alpaca is None:
        return "Alpaca isn't set up (ALPACA_KEY_ID / ALPACA_SECRET, `pip install alpaca-py`)."
    sl = sleeve()
    lines =[f"{'sym':<7}{'qty':>9}{'entry':>9}{'now':>9}{'P&L $':>9}{'P&L%':>8}{'days':>6}{'conv':>6}"]
    for p in sorted(sl["positions"], key=lambda p: p["symbol"]):
        rc = running_conviction(yf_symbol(p["symbol"]))
        days = (time.time() - p["entry_ts"]) / 86400 if p["entry_ts"] else 0
        lines.append(f"{p['symbol']:<7}{p['qty']:>9.4g}{p['entry']:>9.2f}{p['price']:>9.2f}{p['upl']:>+9.2f}"
                     f"{p['pct']:>+7.1f}%{days:>6.0f}{(f'{rc:.2f}' if rc is not None else '-'):>6}")
    if len(lines) == 1:
        lines.append("(no open positions)")
    pending = [r[1] for r in lt_open_rows() if r[2] == "pending"]
    start = json.loads(setting("lt_start") or "null")
    spy_now = price(BENCH)
    foot = [f"Portfolio **${sl['value']:,.2f}** ({(sl['value'] / TOTAL_BUDGET_USD - 1) * 100:+.2f}% on "
            f"${TOTAL_BUDGET_USD:,.0f}) · cash ${sl['cash']:,.2f} · realized {sl['realized']:+,.2f} USD"]
    if start and spy_now:
        bh = TOTAL_BUDGET_USD * spy_now / start["spy"]
        foot.append(f"Buy & hold {BENCH} with ${TOTAL_BUDGET_USD:,.0f} since "
                    f"{datetime.fromtimestamp(start['ts'], ET):%Y-%m-%d}: **${bh:,.2f}** "
                    f"({(bh / TOTAL_BUDGET_USD - 1) * 100:+.2f}%)")
    closed = q("SELECT pnl, pnl_pct, spy_entry, spy_exit FROM lt_trades WHERE status='closed' AND pnl IS NOT NULL")
    if closed:
        ex = [pc - (s1 / s0 - 1) * 100 for _, pc, s0, s1 in closed if s0 and s1]
        foot.append(f"Closed trades: {len(closed)}, win {sum(p > 0 for p, *_ in closed) / len(closed) * 100:.0f}%, "
                    f"avg {sum(pc for _, pc, *_ in closed) / len(closed):+.2f}%"
                    + (f", avg vs {BENCH} {sum(ex) / len(ex):+.2f}%" if ex else ""))
    if pending:
        foot.append("Buy orders not filled yet: " + ", ".join(pending))
    foot.append(f"Paper trading: {lt_trading_state()} · max {LT_MAX_POSITIONS} positions, buy at conviction "
                f">= {LT_BUY_CONV:g}, sell below running {LT_SELL_CONV:g} / horizon end / negative thesis")
    return "```\n" + "\n".join(lines) + "\n```\n" + "\n".join(foot)

def _conv_bucket(c):
    return "conv <0.5" if c < 0.5 else "conv 0.5-0.7" if c < 0.7 else "conv >=0.7"

def _period(days):
    """(since_epoch, label) for an optional number of days; None days = all time."""
    if not days:
        return 0.0, "all time"
    since = time.time() - days * 86400
    return since, f"last {days} day(s) (since {datetime.fromtimestamp(since, ET):%Y-%m-%d})"

def portfolio_period_text(since, label):
    """Paper-portfolio stats for trades in the period, and value vs buy & hold SPY over the period."""
    if not LT_TRADING_ENABLED and not q("SELECT 1 FROM lt_trades LIMIT 1"):
        return "**Paper portfolio:** off (LT_TRADING_ENABLED=false), no trades recorded."
    buys = q("SELECT COUNT(*) FROM lt_trades WHERE submitted_ts >= ? AND status != 'cancelled'", (since,))[0][0]
    closed = q("SELECT pnl, pnl_pct, spy_entry, spy_exit FROM lt_trades WHERE status='closed' AND pnl IS NOT NULL "
               "AND exit_ts >= ?", (since,))
    out = [f"**Paper portfolio ({label}):** {buys} buy(s), {len(closed)} closed trade(s)"]
    if closed:
        ex = [pc - (s1 / s0 - 1) * 100 for _, pc, s0, s1 in closed if s0 and s1]
        out.append(f"Realized P&L {sum(p for p, *_ in closed):+,.2f} USD · win rate "
                   f"{sum(p > 0 for p, *_ in closed) / len(closed) * 100:.0f}% · avg "
                   f"{sum(pc for _, pc, *_ in closed) / len(closed):+.2f}% per trade"
                   + (f" · avg vs {BENCH} {sum(ex) / len(ex):+.2f}%" if ex else ""))
    start = json.loads(setting("lt_start") or "null")
    spy_now = price(BENCH)
    if not start or not spy_now:
        return "\n".join(out)
    if since <= start["ts"]:              # period covers the whole portfolio history
        v0, spy0, d0 = TOTAL_BUDGET_USD, start["spy"], datetime.fromtimestamp(start["ts"], ET).date().isoformat()
    else:                                 # value at the last snapshot before the period (else the first in it)
        day = datetime.fromtimestamp(since, ET).date().isoformat()
        snap = (q("SELECT day, value, spy FROM lt_equity WHERE day < ? ORDER BY day DESC LIMIT 1", (day,)) or
                q("SELECT day, value, spy FROM lt_equity WHERE day >= ? ORDER BY day LIMIT 1", (day,)))
        if not snap:
            return "\n".join(out + ["(no daily value snapshot for that period yet)"])
        d0, v0, spy0 = snap[0]
    v1 = sleeve()["value"]
    bh = v0 * spy_now / spy0
    out.append(f"Value ${v0:,.2f} ({d0}) → **${v1:,.2f}** ({(v1 / v0 - 1) * 100:+.2f}%) · same money in "
               f"{BENCH}: **${bh:,.2f}** ({(spy_now / spy0 - 1) * 100:+.2f}%) · difference {v1 - bh:+,.2f} USD")
    return "\n".join(out)

def report_text(days=None):
    since, label = _period(days)
    n_th, n_pos = q("SELECT COUNT(*), COALESCE(SUM(view='positive'), 0) FROM theses WHERE ts >= ?", (since,))[0]
    rows = q("SELECT c.horizon, c.excess, t.view, t.conviction, t.durable FROM lt_checks c "
             "JOIN theses t ON t.id = c.thesis_id WHERE c.excess IS NOT NULL AND t.ts >= ?", (since,))
    head = f"**Long-term report — theses created {label}:** {n_th} theses, {n_pos} positive"
    if not rows:
        return (head + "\n\nNo horizon reached yet for these theses (the first +1w results come 7 days after a "
                "thesis is tracked).\n\n" + portfolio_period_text(since, label))
    blocks = [head]
    for hz in LT_HORIZONS:
        groups = {}
        for h, ex, view, conv, durable in rows:
            if h != hz:
                continue
            groups.setdefault(view, []).append(ex)
            if view == "positive":
                groups.setdefault("  " + _conv_bucket(conv or 0), []).append(ex)
                groups.setdefault("  durable" if durable else "  one-off", []).append(ex)
        if not groups:
            continue
        order = ["positive", "  conv >=0.7", "  conv 0.5-0.7", "  conv <0.5", "  durable", "  one-off",
                 "neutral", "negative"]
        lines = [f"+{hz:<15}{'n':>4}{'hit%':>7}{'median':>9}{'mean':>9}"]
        for g in order:
            v = groups.get(g)
            if v:
                lines.append(f"{g:<16}{len(v):>4}{sum(x > 0 for x in v) / len(v) * 100:>6.0f}%"
                             f"{statistics.median(v):>+8.2f}%{sum(v) / len(v):>+8.2f}%")
        blocks.append("```\n" + "\n".join(lines) + "\n```")
    return ("\n\n".join(blocks) + f"\n\nReturn vs {BENCH} (excess) from the thesis price (or 15 min after the next "
            "open for off-hours theses) to the first daily close on/after +N days; hit% = beat SPY. "
            "Conviction/durable rows = positive theses only.\n\n" + portfolio_period_text(since, label))

def recent_text(days=30, only_posted=True, limit=25):
    since = time.time() - days * 86400
    cond = "ts >= ?" + (" AND view='positive' AND conviction >= ?" if only_posted else "")
    args = (since, LT_POST_CONV) if only_posted else (since,)
    total = q(f"SELECT COUNT(*) FROM theses WHERE {cond}", args)[0][0]
    rows = q(f"SELECT id, ts, ticker, view, conviction, durable, horizon_months FROM theses WHERE {cond} "
             f"ORDER BY ts DESC LIMIT ?", args + (limit,))
    which = f"positive, conviction >= {LT_POST_CONV:g}" if only_posted else "all views"
    if not rows:
        return f"No theses in the last {days} day(s) ({which})."
    hz = list(LT_HORIZONS)
    lines = [f"{'date':<11}{'ticker':<7}{'view':<5}{'conv':>5}{'dur':>4}{'hz':>4}" + "".join(f"{h:>7}" for h in hz)]
    for tid, ts, tic, view, conv, dur, h in rows:
        chk = dict(q("SELECT horizon, excess FROM lt_checks WHERE thesis_id=? AND excess IS NOT NULL", (tid,)))
        lines.append(f"{datetime.fromtimestamp(ts, ET):%Y-%m-%d} {tic:<7}{view[:3]:<5}{conv:>5.2f}"
                     f"{'yes' if dur else 'no':>4}{f'{h}m':>4}"
                     + "".join(f"{(f'{chk[x]:+.1f}%' if x in chk else '-'):>7}" for x in hz))
    return (f"**Theses, last {days} day(s)** ({which}) — newest first, {len(rows)} of {total}\n"
            "```\n" + "\n".join(lines) + "\n```\n"
            f"Columns 1w..12m = return vs {BENCH} at that horizon (\"-\" = not reached yet). dur = durable.")

def collect_stats(first_day, last_day):
    """Counters for ET days first_day..last_day (date objects), from the stats table and the DB."""
    c = {}
    for key, n in q("SELECT key, SUM(n) FROM stats WHERE day >= ? AND day <= ? GROUP BY key",
                    (first_day.isoformat(), last_day.isoformat())):
        c[key] = n or 0
    t0 = datetime.combine(first_day, dtime(0, 0), ET).timestamp()
    t1 = datetime.combine(last_day + timedelta(days=1), dtime(0, 0), ET).timestamp()
    views = dict(q("SELECT view, COUNT(*) FROM theses WHERE ts >= ? AND ts < ? GROUP BY view", (t0, t1)))
    return {
        "seen": int(c.get("seen", 0)), "duplicate": int(c.get("duplicate", 0)),
        "prefilter": {k.split(":", 1)[1]: int(v) for k, v in c.items() if k.startswith("prefilter:")},
        "llm": {k.split(":", 1)[1]: int(v) for k, v in c.items() if k.startswith("llm_calls:")},
        "tokens_in": int(c.get("tokens_in", 0)), "tokens_out": int(c.get("tokens_out", 0)),
        "theses": {v: views.get(v, 0) for v in ("positive", "neutral", "negative")},
        "posted": q("SELECT COUNT(*) FROM items WHERE posted_ts >= ? AND posted_ts < ?", (t0, t1))[0][0],
        "posted_theses": q("SELECT COUNT(*) FROM theses WHERE posted=1 AND ts >= ? AND ts < ?", (t0, t1))[0][0],
        "bought": q("SELECT COUNT(*) FROM lt_trades WHERE submitted_ts >= ? AND submitted_ts < ? "
                    "AND status != 'cancelled'", (t0, t1))[0][0]}

def _cost(s):
    if not (LLM_COST_IN_PER_M or LLM_COST_OUT_PER_M):
        return None
    return s["tokens_in"] / 1e6 * LLM_COST_IN_PER_M + s["tokens_out"] / 1e6 * LLM_COST_OUT_PER_M

def stats_line(day):
    s = collect_stats(day, day)
    pf = ", ".join(f"{k} {v}" for k, v in sorted(s["prefilter"].items(), key=lambda x: -x[1])) or "none"
    llm = ", ".join(f"{k} {v}" for k, v in sorted(s["llm"].items()))
    cost = _cost(s)
    return (f"stats {day}: seen {s['seen']}, duplicates {s['duplicate']}, prefiltered "
            f"{sum(s['prefilter'].values())} ({pf}), LLM calls {sum(s['llm'].values())} ({llm or 'none'}), "
            f"tokens {s['tokens_in']:,} in / {s['tokens_out']:,} out"
            + (f" ≈ ${cost:,.2f}" if cost is not None else "") +
            f", theses {sum(s['theses'].values())} ({s['theses']['positive']} positive / {s['theses']['neutral']} "
            f"neutral / {s['theses']['negative']} negative), posted {s['posted']} ({s['posted_theses']} theses), "
            f"bought {s['bought']}")

_stats_day = None
def log_daily_stats():
    """One stats line in the log for the previous ET day, when the day changes."""
    global _stats_day
    today = et_today()
    if _stats_day is not None and today != _stats_day:
        try:
            print(stats_line(_stats_day))
        except Exception as e:
            print(f"stats error: {e!r}")
    _stats_day = today

def stats_text(days=1):
    last = et_today()
    first = last - timedelta(days=days - 1)
    s = collect_stats(first, last)
    period = f"today ({last})" if days == 1 else f"last {days} days ({first} .. {last})"
    pf_n = sum(s["prefilter"].values())
    llm_n = sum(s["llm"].values())
    cost = _cost(s)
    lines = [f"**Stats — {period}**",
             f"Items seen: **{s['seen']:,}** · duplicates (same story, other source): {s['duplicate']:,}",
             f"Prefiltered (no LLM call): **{pf_n:,}**"
             + "".join(f"\n  • {k}: {v:,}" for k, v in sorted(s["prefilter"].items(), key=lambda x: -x[1])),
             f"LLM calls: **{llm_n:,}**" + (" (" + ", ".join(f"{k} {v:,}" for k, v in sorted(s["llm"].items())) + ")"
                                            if s["llm"] else ""),
             f"Tokens: {s['tokens_in']:,} in / {s['tokens_out']:,} out · estimated cost: "
             + (f"**${cost:,.2f}**" if cost is not None else
                f"n/a (set LLM_COST_IN_PER_M / LLM_COST_OUT_PER_M for {MODEL})"),
             f"Theses: **{sum(s['theses'].values())}** ({s['theses']['positive']} positive / "
             f"{s['theses']['neutral']} neutral / {s['theses']['negative']} negative)",
             f"Posted to Discord: {s['posted']:,} item(s), {s['posted_theses']} of them long-term theses · "
             f"paper buys: {s['bought']}"]
    if s["seen"]:
        lines.append(f"LLM classify calls per item seen: {s['llm'].get('classify', 0) / s['seen']:.2f}")
    return "\n".join(lines)

def watchlist_text(n=15):
    tics = [r[0] for r in q("SELECT DISTINCT ticker FROM theses WHERE ts > ?", (time.time() - 365 * 86400,))]
    if not tics:
        return "No theses yet."
    held = {yf_symbol(r[1]) for r in lt_open_rows()}
    data = []
    for tic in tics:
        rc = running_conviction(tic)
        last = q("SELECT ts, view, conviction, horizon_months, thesis FROM theses WHERE ticker=? "
                 "ORDER BY ts DESC LIMIT 1", (tic,))[0]
        cnt = q("SELECT COUNT(*) FROM theses WHERE ticker=?", (tic,))[0][0]
        data.append((rc or 0, tic, last, cnt))
    data.sort(key=lambda x: -x[0])
    out = [f"**Watchlist** — top {min(n, len(data))} of {len(data)} tickers by running conviction"]
    for rc, tic, (ts, view, conv, h, th), cnt in data[:n]:
        out.append(f"**{tic}** {rc:.2f}{' 📦' if tic in held else ''} · {cnt} thesis(es) · latest "
                   f"{datetime.fromtimestamp(ts, ET):%Y-%m-%d} {view} {conv:.2f}, {h}m: {th[:170]}")
    return "\n\n".join(out)

def thesis_text(ticker):
    tic = ticker.strip().upper().replace(".", "-")
    rows = q("SELECT id, ts, view, conviction, horizon_months, durable, thesis, priced_in, link, trade_status "
             "FROM theses WHERE ticker=? ORDER BY ts DESC LIMIT 8", (tic,))
    if not rows:
        return f"No theses for {tic} yet."
    rc = running_conviction(tic)
    total = q("SELECT COUNT(*) FROM theses WHERE ticker=?", (tic,))[0][0]
    out = [f"**{tic}** — running conviction **{rc:.2f}** ({total} thesis(es), newest first)"]
    for tid, ts, view, conv, h, dur, th, pin, link, tst in rows:
        chk = q("SELECT horizon, excess FROM lt_checks WHERE thesis_id=? AND excess IS NOT NULL", (tid,))
        perf = ", ".join(f"+{hz} {ex:+.1f}%" for hz, ex in sorted(chk, key=lambda r: LT_HORIZONS[r[0]]))
        out.append(f"**{datetime.fromtimestamp(ts, ET):%Y-%m-%d}** {view} · conviction {conv:.2f} · {h}m · "
                   f"{'durable' if dur else 'one-off'}{f' · portfolio: {tst}' if tst else ''}\n{th[:400]}\n"
                   f"*Priced in:* {pin[:200]}" + (f"\n*vs {BENCH}:* {perf}" if perf else "") +
                   (f"\n<{link}>" if link else ""))
    return "\n\n".join(out)

# ---------------- follow-up questions ----------------
def answer_question(item_id, question, user):
    row = q("SELECT source,title,link,ticker,text,analysis,ts FROM items WHERE id=?", (item_id,))
    if not row:
        return None
    _, _, link, tic, text, analysis, ts = row[0]
    seen_at = datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ctx = (f"NEWS ITEM (seen by the bot at {seen_at}, now {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)\n"
           f"{text}\nLINK: {link}\nBOT'S INITIAL ANALYSIS: {analysis}")
    th = q("SELECT view, conviction, horizon_months, durable, thesis, priced_in, risks, watch_for, p0 FROM theses "
           "WHERE item_id=? ORDER BY ts DESC LIMIT 1", (item_id,))
    if th:
        v, cv, h, d, txt, pin, risks, watch, p0 = th[0]
        ctx += (f"\nBOT'S LONG-TERM THESIS: {v}, conviction {cv:.2f}, {h} months, "
                f"{'durable' if d else 'one-off'}. {txt} Priced in: {pin} Risks: {risks} Watch for: {watch}")
    if tic:
        p = price(tic)
        p0 = th[0][8] if th else None
        if p:
            ctx += f"\nCURRENT PRICE {tic}: {p:.2f}"
            if p0:
                ctx += f" ({(p / p0 - 1) * 100:+.2f}% since tracking started at {p0:.2f})"
    msgs = [{"role": "system", "content": ANSWER_PROMPT + "\n\n" + ctx}]
    for qq, aa in reversed(q("SELECT question, answer FROM qa WHERE item_id=? ORDER BY ts DESC LIMIT 4",
                             (item_id,))):
        msgs += [{"role": "user", "content": qq}, {"role": "assistant", "content": aa}]
    msgs.append({"role": "user", "content": question})
    ans = chat(msgs, 4096, purpose="ask_ai").strip()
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

async def _slow_reply(interaction, fn, *args):
    """Defer (yfinance/Alpaca calls can take > 3 s), run fn in a thread, reply with its text split into
    Discord-sized messages, or with the error."""
    await interaction.response.defer(thinking=True)
    try:
        text = await asyncio.to_thread(fn, *args)
    except Exception as e:
        print(f"/{interaction.command.name if interaction.command else '?'} error: {e!r}")
        text = f"Couldn't get that right now: {e}"
    msgs = split_msg(text)
    if len(msgs) <= 4:                    # up to 4 messages; longer replies come as a .txt attachment
        for m in msgs:
            await interaction.followup.send(m)
    else:
        name = interaction.command.name if interaction.command else "reply"
        await interaction.followup.send(
            f"{msgs[0][:1500]}\n\n… full reply ({len(text):,} characters) attached.",
            file=discord.File(io.BytesIO(text.encode("utf-8")), filename=f"{name}_{et_today()}.txt"))

@tree.command(name="watchlist", description="Tickers by running long-term conviction, with their latest thesis")
async def watchlist_cmd(interaction: discord.Interaction):
    await _slow_reply(interaction, watchlist_text)

@tree.command(name="thesis", description="History of the bot's long-term theses for one ticker")
@app_commands.describe(ticker="e.g. AAPL")
async def thesis_cmd(interaction: discord.Interaction, ticker: str):
    await _slow_reply(interaction, thesis_text, ticker)

@tree.command(name="report", description="Theses vs SPY at +1w..+12m by conviction/durable, plus paper portfolio stats")
@app_commands.describe(days="Only theses (and trades) from the last N days; leave empty for all time")
async def report_cmd(interaction: discord.Interaction, days: app_commands.Range[int, 1, 3650] = None):
    await _slow_reply(interaction, report_text, days)

@tree.command(name="ltreport", description="Same as /report")
@app_commands.describe(days="Only theses (and trades) from the last N days; leave empty for all time")
async def ltreport_cmd(interaction: discord.Interaction, days: app_commands.Range[int, 1, 3650] = None):
    await _slow_reply(interaction, report_text, days)

@tree.command(name="recent", description="Recent theses (newest first) with their return vs SPY at each horizon")
@app_commands.describe(days="Look back N days (default 30, max 365)",
                       only_posted="Only theses that were posted (positive, conviction >= LT_POST_CONV); default true")
async def recent_cmd(interaction: discord.Interaction, days: app_commands.Range[int, 1, 365] = 30,
                     only_posted: bool = True):
    await _slow_reply(interaction, recent_text, days, only_posted)

@tree.command(name="stats", description="Items seen, prefiltered, LLM calls and cost, theses, posts, buys")
@app_commands.describe(days="Today only (1, default) or the last N days")
async def stats_cmd(interaction: discord.Interaction, days: app_commands.Range[int, 1, 365] = 1):
    await _slow_reply(interaction, stats_text, days)

@tree.command(name="portfolio", description="Long-term paper portfolio vs buy & hold SPY")
async def portfolio_cmd(interaction: discord.Interaction):
    await _slow_reply(interaction, portfolio_text)

@tree.command(name="latency", description="Per-source delay (publish -> arrival / post) and who's first (7 days)")
async def latency_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(latency_text))

@tree.command(name="pause", description="Stop the bot from opening new paper positions (sells keep running)")
@app_commands.default_permissions(manage_guild=True)
async def pause_cmd(interaction: discord.Interaction):
    await asyncio.to_thread(set_setting, "paused", "1")
    print(f"[lt] paused by {interaction.user}")
    await interaction.response.send_message("⏸️ Paused: no new paper buys. Open positions are still sold on a "
                                            "negative thesis / low conviction / horizon end. Use /resume to continue.")

@tree.command(name="resume", description="Allow the bot to open new paper positions again")
@app_commands.default_permissions(manage_guild=True)
async def resume_cmd(interaction: discord.Interaction):
    await asyncio.to_thread(set_setting, "paused", "0")
    print(f"[lt] resumed by {interaction.user}")
    await interaction.response.send_message(f"▶️ Resumed. Paper trading: {await asyncio.to_thread(lt_trading_state)}")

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
                if ch_id == LT_CHANNEL_ID:            # link trade messages to the posted thesis
                    q("UPDATE theses SET msg_url=? WHERE item_id=? AND posted=1", (msg.jump_url, item_id),
                      commit=True)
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
        print("tracking error:", e); return
    await send_posts(posts or [])         # horizon follow-ups for posted theses

@tasks.loop(seconds=TRADE_LOOP_SEC)
async def trader():
    try:
        await asyncio.to_thread(lt_trading_tick)
    except Exception as e:
        print(f"[lt] loop error: {e!r}")

alpaca_task = None

@client.event
async def on_ready():
    global alpaca_task, bot_loop
    bot_loop = asyncio.get_running_loop()
    if not tracker.is_running():          # on_ready fires again after reconnects: start things once
        client.add_view(AskView())        # re-attach "Ask AI" buttons on old messages
        if alpaca is None:
            print("Market hours: Alpaca not configured" + ("" if HAVE_ALPACA_PY else " (pip install alpaca-py)")
                  + " — using the 9:30-16:00 ET fallback for tracking; paper portfolio unavailable")
        print(f"[lt] long-term analysis for 'up' items with confidence >= {LT_MIN_CONF:g}, market cap >= "
              f"{usd_short(MIN_MARKET_CAP_USD)}, price >= ${MIN_PRICE:g}; posting positive theses with conviction "
              f">= {LT_POST_CONV:g} to channel {LT_CHANNEL_ID}")
        if LT_TRADING_ENABLED and alpaca is not None:
            trader.start()
            print(f"[lt] PAPER portfolio on: ${TOTAL_BUDGET_USD:,.0f}, max {LT_MAX_POSITIONS} positions, buy at "
                  f"conviction >= {LT_BUY_CONV:g} (regular hours only); messages to channel {TRADES_CHANNEL_ID}; "
                  f"state: {lt_trading_state()}")
        elif LT_TRADING_ENABLED:
            print("[lt] LT_TRADING_ENABLED=true but Alpaca isn't configured — paper portfolio is off")
        else:
            print("[lt] paper portfolio off (LT_TRADING_ENABLED=false)")
        print(f"prefilter: {len(PREFILTER)} pattern(s) "
              f"({'PREFILTER_PATTERNS' if os.getenv('PREFILTER_PATTERNS') else 'defaults'}), non-English check "
              f"{'with langdetect' if HAVE_LANGDETECT else 'non-Latin script only (pip install langdetect for more)'}")
        old = q("SELECT COUNT(*) FROM trades WHERE status IN ('pending','open','closing')")[0][0]
        if old:
            print(f"NOTE: {old} day-trading position(s) from the old mode are still open in the DB. Their Alpaca "
                  "bracket legs (take-profit / stop-loss) keep working, but max-hold exits are no longer managed "
                  "— close them in the Alpaca dashboard if needed.")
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
