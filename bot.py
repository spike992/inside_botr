"""
Discord stock-news alert bot with % tracking.

- Polls press-release wires + SEC 8-K filings every POLL_SECONDS
- Amazon Ergo (Bedrock) decides if an item is a likely upward catalyst
- Posts alerts to a Discord channel, then follow-ups after 15m / 1h / 1d with the % move
- Slash commands: /report (hit-rate and avg %), /recent (last alerts)

Run:  python bot.py
"""
import os, re, json, time, sqlite3, html, asyncio, threading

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
POLL_SEC = int(os.getenv("POLL_SECONDS", "60"))
CHECKPOINTS = {15: "15m", 60: "1h", 1440: "1d"}   # minutes after alert
BENCH = "SPY"
 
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
    """)

def q(sql, args=(), commit=False):
    with lock:
        cur = db.execute(sql, args)
        rows = cur.fetchall()
        if commit:
            db.commit()
        return rows

def seen(key):
    if q("SELECT 1 FROM seen WHERE id=?", (key,)):
        return True
    q("INSERT INTO seen VALUES (?)", (key,), commit=True)
    return False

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

def classify(text):
    kw = {} if REASONING == "off" else {"reasoning_effort": REASONING}
    r = llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": text[:6000]}],
        max_completion_tokens=8192,
        **kw,
    )
    m = re.search(r"\{.*\}", r.choices[0].message.content or "", re.S)
    return json.loads(m.group(0)) if m else None

_cik_map = None
def cik_to_ticker(cik):
    global _cik_map
    if _cik_map is None:
        try:
            data = requests.get("https://www.sec.gov/files/company_tickers.json",
                                headers=SEC_HEADERS, timeout=30).json()
            _cik_map = {int(v["cik_str"]): v["ticker"] for v in data.values()}
        except Exception:
            _cik_map = {}
    return _cik_map.get(int(cik))

def edgar_text(index_url):
    try:
        idx = requests.get(index_url, headers=SEC_HEADERS, timeout=20).text
        links = re.findall(r'href="(/Archives/edgar/data/[^"]+\.htm)"', idx)
        ex = [l for l in links if re.search(r"ex-?99", l, re.I)]
        if ex:
            time.sleep(0.2)
            doc = requests.get("https://www.sec.gov" + ex[0], headers=SEC_HEADERS, timeout=20).text
            return strip_html(doc)[:5000]
    except Exception:
        pass
    return ""

# ---------------- one polling cycle (runs in a worker thread) ----------------
def new_items():
    for src, url in FEEDS.items():
        try:
            hdr = SEC_HEADERS if src.startswith("edgar") else {"User-Agent": "Mozilla/5.0"}
            feed = feedparser.parse(requests.get(url, headers=hdr, timeout=20).content)
        except Exception as e:
            print(f"[{src}] fetch error: {e}"); continue
        for e in feed.entries:
            key = e.get("id") or e.get("link")
            if not key or seen(key):
                continue
            title, summary, link = e.get("title", ""), strip_html(e.get("summary", "")), e.get("link", "")
            hint = None
            if src == "edgar_8k":
                if not any(f"Item {i}" in summary for i in EDGAR_ITEMS):
                    continue
                m = re.search(r"\((\d{10})\)", title)
                hint = cik_to_ticker(m.group(1)) if m else None
                if not hint:
                    continue
                summary += "\n" + edgar_text(link)
            elif not re.search(r"(NYSE|NASDAQ|Nasdaq|NYSE American|OTC)\s*:", title + " " + summary):
                continue
            yield src, title, summary, link, hint

def process(src, title, summary, link, hint):
    text = f"SOURCE: {src}\nTITLE: {title}\n" + (f"KNOWN TICKER: {hint}\n" if hint else "") + f"TEXT: {summary}"
    try:
        c = classify(text)
    except Exception as e:
        print("LLM error:", e); return None
    if not c:
        return []
    posts = []
    tldr = (c.get("tldr") or "").strip()
    direction = c.get("direction", "neutral")
    tic = str(c.get("ticker") or "").upper().replace(".", "-") or None
    conf = float(c.get("confidence") or 0)

    # 1) bullish alert (tracked for %)
    if direction == "up" and tic:
        p0, b0 = price(tic), price(BENCH)
        if p0 is None:
            print(f"skip  {tic:<6} no price (yfinance) {title[:70]}")
        else:
            notify = conf >= MIN_CONF
            q("INSERT INTO alerts (ts,source,title,link,ticker,event,confidence,notified,p0,b0) VALUES (?,?,?,?,?,?,?,?,?,?)",
              (time.time(), src, title, link, tic, c.get("event"), conf, int(notify), p0, b0), commit=True)
            print(f"{'ALERT' if notify else 'track'} {tic} {conf:.2f} {title[:80]}")
            if notify:
                emb = discord.Embed(title=f"📈 {tic} — {c.get('event')}", url=link or None,
                                    description=f"**{title[:240]}**\n{tldr}\n*Why bullish:* {c.get('reason', '')}",
                                    color=0x2ecc71)
                emb.add_field(name="Confidence", value=f"{conf:.2f}")
                emb.add_field(name="Price at alert", value=f"{p0:.2f}")
                emb.set_footer(text=src)
                posts.append((CHANNEL_ID, emb))
                return posts              # posted as alert; don't duplicate it in the news feed

    # 2) every other relevant economy item -> news feed with TL;DR
    if c.get("relevant"):
        icon, color = {"up": ("🟢", 0x2ecc71), "down": ("🔴", 0xe74c3c)}.get(direction, ("⚪", 0x95a5a6))
        head = f"{icon} {tic + ' — ' if tic else ''}{c.get('event') or 'News'}"
        emb = discord.Embed(title=head[:250], url=link or None,
                            description=f"{tldr or title[:240]}", color=color)
        emb.set_footer(text=f"{src} · {title[:150]}")
        posts.append((NEWS_CHANNEL_ID, emb))
        print(f"news  {tic or '-':<6} {direction:<7} {title[:80]}")
    else:
        print(f"skip  {tic or '-':<6} irrelevant {title[:80]}")
    return posts

def run_checks():
    msgs, now = [], time.time()
    for aid, ts, tic, p0, b0, notified in q("SELECT id,ts,ticker,p0,b0,notified FROM alerts WHERE ts > ?",
                                            (now - 2 * 86400,)):
        for mins, label in CHECKPOINTS.items():
            if now < ts + mins * 60 or q("SELECT 1 FROM checks WHERE alert_id=? AND minutes=?", (aid, mins)):
                continue
            p, b = price(tic), price(BENCH)
            if p is None:
                continue
            pct = (p / p0 - 1) * 100
            excess = pct - ((b / b0 - 1) * 100 if b and b0 else 0)
            q("INSERT INTO checks VALUES (?,?,?,?,?,?)", (aid, mins, p, b, pct, excess), commit=True)
            if notified:
                icon = "🟢" if pct > 0 else "🔴"
                msgs.append((CHANNEL_ID, f"{icon} **{tic}** after {label}: **{pct:+.2f}%** (vs SPY {excess:+.2f}%)"))
    return msgs

first_cycle = True
def cycle():
    """Returns a list of things to post (embeds or strings)."""
    global first_cycle
    out, n = [], 0
    for it in new_items():
        if first_cycle:
            continue                      # first pass after start: only mark existing items as seen
        n += 1
        out += process(*it) or []
    if n:
        print(f"-- checked {n} new item(s) with Ergo")
    first_cycle = False
    out += run_checks()
    return out

# ---------------- reports ----------------
def report_text():
    lines = [f"{'chk':<5}{'group':<10}{'n':>4}{'hit%':>8}{'avg%':>9}{'vsSPY':>9}"]
    for mins, label in CHECKPOINTS.items():
        for name, cond in (("notified", "a.notified=1"), ("all", "1=1")):
            rows = q(f"SELECT c.pct, c.excess FROM checks c JOIN alerts a ON a.id=c.alert_id "
                     f"WHERE c.minutes=? AND {cond}", (mins,))
            if rows:
                n = len(rows)
                hit = sum(r[0] > 0 for r in rows) / n * 100
                lines.append(f"{label:<5}{name:<10}{n:>4}{hit:>7.1f}%"
                             f"{sum(r[0] for r in rows)/n:>+8.2f}%{sum(r[1] for r in rows)/n:>+8.2f}%")
    if len(lines) == 1:
        return "No checkpoints yet — wait at least 15 minutes after the first alert."
    return "```\n" + "\n".join(lines) + "\n```"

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

# ---------------- discord ----------------
intents = discord.Intents.default()
client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)

@tree.command(name="report", description="Hit-rate and average % move after alerts")
async def report_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(report_text))

@tree.command(name="recent", description="Last 10 alerts with their 1h / 1d % move")
async def recent_cmd(interaction: discord.Interaction):
    await interaction.response.send_message(await asyncio.to_thread(recent_text))

@tasks.loop(seconds=POLL_SEC)
async def poller():
    try:
        posts = await asyncio.to_thread(cycle)
    except Exception as e:
        print("cycle error:", e); return
    for ch_id, p in posts:
        try:
            channel = client.get_channel(ch_id) or await client.fetch_channel(ch_id)
            if isinstance(p, discord.Embed):
                await channel.send(embed=p)
            else:
                await channel.send(p)
        except Exception as e:
            print(f"discord send error (channel {ch_id}): {e}")

@client.event
async def on_ready():
    if not poller.is_running():
        poller.start()                    # start polling even if command sync fails
    print(f"Logged in as {client.user}. Polling every {POLL_SEC}s.")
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
