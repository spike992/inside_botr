"""
Discord stock-news alert bot with % tracking.

- Polls press-release wires + SEC 8-K filings every POLL_SECONDS
- Amazon Ergo (Bedrock) decides if an item is a likely upward catalyst
- Posts alerts to a Discord channel, then follow-ups after 15m / 1h / 1d with the % move
  (alerts outside regular market hours are tracked from the next market open)
- Every posted item has an "Ask AI" button for follow-up questions about that news
- New items are analysed in parallel (WORKERS threads) and posted as soon as each one is done
- Slash commands: /report (hit-rate and avg %), /recent (last alerts), /latency (publish -> post lag)

Run:  python bot.py
"""
import os, re, json, time, sqlite3, html, asyncio, threading, calendar, math, statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone, time as dtime
from zoneinfo import ZoneInfo

import requests, feedparser, yfinance as yf
import discord
from discord import app_commands
from discord.ext import tasks
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ---------------- config ----------------
DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
CHANNEL_ID = int(os.environ["DISCORD_CHANNEL_ID"])                     # bullish alerts + % follow-ups
NEWS_CHANNEL_ID = int(os.getenv("DISCORD_NEWS_CHANNEL_ID") or CHANNEL_ID)  # all economy news with TL;DR
GUILD_ID = os.getenv("DISCORD_GUILD_ID")          # optional: makes slash commands appear instantly
SEC_UA = os.environ["SEC_USER_AGENT"]             # e.g. "Gasper Test gasper@example.com"
MODEL = os.getenv("MODEL", "global.amazon.ergo-1.0")
MIN_CONF = float(os.getenv("MIN_CONFIDENCE", "0.7"))
POLL_SEC = int(os.getenv("POLL_SECONDS", "30"))
WORKERS = int(os.getenv("WORKERS", "6"))          # items analysed in parallel
SEC_MIN_INTERVAL = 0.125                          # <= 8 req/s to sec.gov (fair-access limit is 10)
CHECKPOINTS = {15: "15m", 60: "1h", 1440: "1d"}   # minutes after alert (or after next open)
BENCH = "SPY"
MAX_TRIES = 3                                     # LLM attempts per item before giving up

ET = ZoneInfo("America/New_York")
MARKET_OPEN, MARKET_CLOSE = dtime(9, 30), dtime(16, 0)   # NYSE holidays are not handled

FEEDS = {
    "prnewswire": "https://www.prnewswire.com/rss/news-releases-list.rss",
    "globenewswire": "https://www.globenewswire.com/RssFeed/orgclass/1/feedTitle/GlobeNewswire%20-%20News%20about%20Public%20Companies",
    "edgar_8k": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&company=&dateb=&owner=include&start=0&count=40&output=atom",
}
EDGAR_ITEMS = ("1.01", "2.01", "2.02", "7.01", "8.01")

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
 "direction": "up" | "down" | "neutral", "confidence": <0..1>, "reason": "<one sentence>"}
relevant = economy/markets/business news an investor would care about (earnings, deals, guidance, contracts,
regulatory decisions, layoffs, financing, macro data). Not relevant: awards, webinars, conference appearances,
product marketing fluff, law-firm "investigation" ads.
Rules: ticker must be the company whose stock would move (for M&A: the target usually moves up).
Use null ticker if not a US-listed company. Be conservative; routine PR = neutral."""

ANSWER_PROMPT = """You are a markets assistant in a Discord server. People ask follow-up questions about
the news item below. Ground your answer in the item text. You may add general finance/market knowledge,
but say clearly when something is not stated in the item or when you are unsure, and never invent figures.
Keep answers under 180 words, plain text. Don't tell people to buy or sell."""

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
    """)
    # migrate older databases
    # alerts.session: regular | pre | post | closed;  base_ts: time % tracking starts;  p_prev: last price at alert
    # items.pub_ts: feed publish time (UTC epoch);  posted_ts: when it was posted to Discord
    for table, col in (("alerts", "session TEXT"), ("alerts", "base_ts REAL"), ("alerts", "p_prev REAL"),
                       ("alerts", "item_id INTEGER"), ("items", "pub_ts REAL"), ("items", "posted_ts REAL")):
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

def market_session(ts):
    d = datetime.fromtimestamp(ts, ET)
    if d.weekday() >= 5:
        return "closed"
    if d.time() < MARKET_OPEN:
        return "pre"
    return "regular" if d.time() < MARKET_CLOSE else "post"

def next_open(ts):
    d = datetime.fromtimestamp(ts, ET)
    day = d.date()
    if d.weekday() >= 5 or d.time() >= MARKET_OPEN:
        day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, MARKET_OPEN, ET).timestamp()

def chat(messages, max_tokens):
    kw = {} if REASONING == "off" else {"reasoning_effort": REASONING}
    r = llm.chat.completions.create(model=MODEL, messages=messages, max_completion_tokens=max_tokens, **kw)
    return r.choices[0].message.content or ""

def extract_json(s):
    """First JSON object in s that looks like a classification (tolerates extra text/braces)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(s, i)
        except ValueError:
            continue
        if isinstance(obj, dict) and ("direction" in obj or "relevant" in obj):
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

def new_items():
    """Yields (key, src, title, summary, link, hint, pub_ts). Items yielded are NOT marked seen yet."""
    for src, url in FEEDS.items():
        try:
            if src.startswith("edgar"):
                resp = sec_get(url)
            else:
                resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            feed = feedparser.parse(resp.content)
        except Exception as e:
            print(f"[{src}] fetch error: {e}"); continue
        first = src not in primed
        for e in feed.entries:
            key = e.get("id") or e.get("link")
            if not key or is_seen(key):
                continue
            if first:                     # first successful fetch: only mark the backlog as seen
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
                    continue              # SEC map unavailable: leave unseen, retry next cycle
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
            q("INSERT INTO alerts (ts,source,title,link,ticker,event,confidence,notified,p0,b0,"
              "session,base_ts,p_prev,item_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
              (now, src, title, link, tic, event, conf, int(notify), p0, b0, session, base_ts, p_prev, item_id),
              commit=True)
            print(f"{'ALERT' if notify else 'track'} {tic} {conf:.2f} [{session}] {title[:80]}")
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
executor = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="item")

def handle_item(loop, key, src, title, summary, link, hint, pub_ts):
    """Worker thread: analyse one item and post it to Discord the moment it's done."""
    try:
        res = process(src, title, summary, link, hint, pub_ts)
    except Exception as e:                # one bad item must not affect the others
        print(f"process error: {e!r} — {title[:80]}"); res = None
    if res is None:
        with fails_lock:
            fails[key] = fails.get(key, 0) + 1
            give_up = fails[key] >= MAX_TRIES
        if not give_up:
            return                        # stays unseen -> retried next cycle
        print(f"giving up after {MAX_TRIES} tries: {title[:80]}")
        res = []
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
        print(f"lag   {src:<14} {lag:>7}  {title[:70]}")

def cycle(loop):
    """Runs in a thread. Items are posted by the workers as they finish; returns the
    % follow-up messages as a list of (channel_id, text, None) for the poller to send."""
    t0 = time.monotonic()
    futs, keys = [], set()
    for key, *it in new_items():          # workers start while later feeds are still being fetched
        if key in keys:
            continue
        keys.add(key)
        futs.append(executor.submit(handle_item, loop, key, *it))
    for f in futs:                        # wait, so the next cycle can't pick up in-flight items
        try:
            f.result()
        except Exception as e:
            print("worker error:", e)
    try:
        out = run_checks()
    except Exception as e:
        print("checks error:", e); out = []
    if futs:
        print(f"-- checked {len(futs)} new item(s) with Ergo, cycle took {time.monotonic() - t0:.1f}s")
    return out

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
    rows = q("SELECT source, posted_ts - pub_ts FROM items "
             "WHERE pub_ts IS NOT NULL AND posted_ts IS NOT NULL AND posted_ts > ?",
             (time.time() - days * 86400,))
    if not rows:
        return f"No posted items with a publish time in the last {days} days yet."
    by_src = {}
    for src, lag in rows:
        by_src.setdefault(src, []).append(lag)
    by_src["ALL"] = [lag for _, lag in rows]

    def p90(v):
        v = sorted(v)
        return v[max(0, math.ceil(0.9 * len(v)) - 1)]          # nearest-rank percentile

    def dur(s):
        return f"{s:.0f}s" if abs(s) < 120 else f"{s / 60:.1f}m"

    lines = [f"{'source':<15}{'n':>5}{'median':>9}{'p90':>9}"]
    for src in sorted(by_src, key=lambda s: (s == "ALL", s)):
        v = by_src[src]
        lines.append(f"{src:<15}{len(v):>5}{dur(statistics.median(v)):>9}{dur(p90(v)):>9}")
    return ("```\n" + "\n".join(lines) + "\n```\n"
            f"lag = feed publish time → posted to Discord, last {days} days")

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

@tree.command(name="latency", description="Median / p90 delay from publish to Discord post, per source (7 days)")
async def latency_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(latency_text))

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
async def poller():
    try:
        posts = await asyncio.to_thread(cycle, asyncio.get_running_loop())
    except Exception as e:
        print("cycle error:", e); return
    await send_posts(posts)               # % follow-ups (news items were already posted by the workers)

@client.event
async def on_ready():
    if not poller.is_running():
        client.add_view(AskView())        # re-attach "Ask AI" buttons on old messages
        poller.start()                    # start polling even if command sync fails
    print(f"Logged in as {client.user}. Polling every {POLL_SEC}s with {WORKERS} workers.")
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
