
#!/usr/bin/env python3
"""
dcx_pump_scanner.py
- Uses CoinDCX public endpoints to fetch tickers + 1m candles
- Computes simple signals and a pump score per INR-pair
- Produces two lists: "Gems" (3-5) and "Pumping Coins" (top N)
- Optional: sends summary to Telegram if BOT_TOKEN and CHAT_ID env vars set

Notes:
- This script runs once (no infinite loop). Run every minute on your host (Replit / cron / scheduler).
- Adjust thresholds/weights below as you test for 7-8 days.
"""

import requests, time, math, os, statistics
from collections import deque

# ---------------- CONFIG ----------------
TICKERS_URL = "https://api.coindcx.com/exchange/ticker"
CANDLES_URL = "https://public.coindcx.com/market_data/candles"  # pair, interval, limit (works as: ?pair=PAIR&interval=1m&limit=60)
# If that endpoint fails, the script will handle exceptions.

BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")

# tuning
CANDLES_MINUTES = 60         # fetch last 60 x 1m candles where possible
VOL_SPIKE_MIN_RATIO = 2.0    # minimum vol spike for candidate
GEMS_MAX = 5                 # top 3-5 gems
PUMP_TOP_N = 12              # how many top scored to show in pumping list
MIN_24H_VOL = 1000.0         # ignore ultra-dust pairs (in base units); adjust after observing
SMALL_LIQUIDITY_THRESH = 2000000.0  # treat pairs with 24h volume < this as smaller (proxy)

# weights for score (sum to 1)
WEIGHT_VOL = 0.35
WEIGHT_PRICE = 0.30
WEIGHT_RSI = 0.15
WEIGHT_LIQ = 0.20

# ---------------- HELPERS ----------------
def send_telegram_message(text):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram env vars not set. Skipping Telegram send.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=15)
    except Exception as e:
        print("Telegram send failed:", e)

def fetch_json(url, params=None):
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        # print("fetch_json error:", e)
        return None

def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

# simple RSI implementation over close prices list (period n)
def compute_rsi(closes, n=5):
    if not closes or len(closes) < n+1:
        return None
    gains = []
    losses = []
    for i in range(1, n+1):
        diff = closes[-i] - closes[-i-1]
        if diff > 0:
            gains.append(diff)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(diff))
    avg_gain = sum(gains)/n
    avg_loss = sum(losses)/n
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# clamp helper
def clamp(x, a, b):
    return max(a, min(b, x))

# normalise a positive metric to 0..1 given expected range
def norm_ratio(value, scale):
    if value <= 0:
        return 0.0
    return clamp(value/scale, 0.0, 1.0)

# ---------------- SIGNALS & SCORING ----------------
def score_pair(pair, ticker_info, candles_1m):
    # ticker_info: dict from /ticker item
    # candles_1m: list of candles, each assumed [timestamp, open, high, low, close, volume] or dict - handle both
    
    last_price = safe_float(ticker_info.get("last_price") or ticker_info.get("last") or ticker_info.get("price", 0))
    vol24 = safe_float(ticker_info.get("volume") or ticker_info.get("base_volume") or ticker_info.get("volume_24h") or 0)
    change_24h = safe_float(ticker_info.get("change_24_hour") or ticker_info.get("price_change_percent") or 0)

    # parse candles list robustly
    closes = []
    vols = []
    if isinstance(candles_1m, list):
        for c in candles_1m:
            try:
                # if list-like [ts, open, high, low, close, volume]
                if isinstance(c, list) or isinstance(c, tuple):
                    closes.append(safe_float(c[4]))
                    vols.append(safe_float(c[5]))
                elif isinstance(c, dict):
                    # handle dict format
                    closes.append(safe_float(c.get("close") or c.get("c") or c.get("close_price")))
                    vols.append(safe_float(c.get("volume") or c.get("v") or 0))
            except:
                continue

    # require some candle data
    if len(closes) < 6:
        # insufficient data -> return low score
        return None

    # compute volumes
    # vol_5m: last 5 candle volumes sum
    vol_5m = sum(vols[-5:]) if len(vols) >= 5 else sum(vols)
    vol_15m = sum(vols[-15:]) if len(vols) >= 15 else sum(vols)
    vol_60m = sum(vols[-60:]) if len(vols) >= 60 else sum(vols)

    # safer avg: average volume per 5-min over last hour: vol_60m / 12
    avg_5m_eq = (vol_60m / 12.0) if vol_60m > 0 else max(1.0, vol_5m)  # avoid zero

    vol_ratio = vol_5m / max(1.0, avg_5m_eq)

    # price changes
    close_now = closes[-1]
    close_5m_ago = closes[-5] if len(closes) >= 6 else closes[0]
    close_15m_ago = closes[-15] if len(closes) >= 16 else closes[0]

    price_pct_5m = ((close_now - close_5m_ago) / close_5m_ago) * 100.0 if close_5m_ago > 0 else 0.0
    price_pct_15m = ((close_now - close_15m_ago) / close_15m_ago) * 100.0 if close_15m_ago > 0 else 0.0

    # RSI short
    rsi5 = compute_rsi(closes, n=5)
    rsi5 = rsi5 if rsi5 is not None else 50.0

    # liquidity proxy: use 24h volume as liquidity; smaller volume -> higher "small-cap" score
    # map vol24 to liq_score in 0..1 where low vol -> close to 1
    # e.g., threshold = SMALL_LIQUIDITY_THRESH
    liq_score = 1.0 - clamp(math.log1p(vol24) / math.log1p(SMALL_LIQUIDITY_THRESH), 0.0, 1.0)

    # sub-scores 0..1
    vol_score = clamp((vol_ratio - 1.0) / 4.0, 0.0, 1.0)  # vol_ratio 1..5 mapped
    price_score = clamp(price_pct_5m / 8.0, 0.0, 1.0)     # 0..8% maps to 0..1
    rsi_score = 0.0
    # reward mid RSI moves (not overbought). If RSI < 70 then good; if < 50 that's stronger.
    if rsi5 < 35:
        rsi_score = 0.6
    elif rsi5 < 50:
        rsi_score = 0.8
    elif rsi5 < 70:
        rsi_score = 0.6
    else:
        rsi_score = 0.2

    # final weighted score
    score = 100.0 * (
        WEIGHT_VOL * vol_score +
        WEIGHT_PRICE * price_score +
        WEIGHT_RSI * rsi_score +
        WEIGHT_LIQ * liq_score
    )

    data = {
        "pair": pair,
        "last_price": close_now,
        "vol24": vol24,
        "vol_5m": vol_5m,
        "vol_ratio": round(vol_ratio, 2),
        "price_pct_5m": round(price_pct_5m, 3),
        "price_pct_15m": round(price_pct_15m, 3),
        "rsi5": round(rsi5, 2),
        "liq_score": round(liq_score, 3),
        "vol_score": round(vol_score,3),
        "price_score": round(price_score,3),
        "rsi_score": round(rsi_score,3),
        "pump_score": round(score, 2)
    }
    return data

# ---------------- MAIN WORKFLOW ----------------
def build_watchlist(limit_pairs=None, verbose=False):
    # 1) Fetch tickers
    tickers = fetch_json(TICKERS_URL)
    if not tickers:
        print("Failed to fetch tickers.")
        return []

    # filter INR pairs
    inr_pairs = []
    for t in tickers:
        # coinDCX uses 'market' field like 'BTCINR'
        m = t.get("market") or t.get("pair") or t.get("ticker")
        if not m:
            continue
        if str(m).upper().endswith("INR"):
            inr_pairs.append(t)
    if verbose:
        print("INR pairs:", len(inr_pairs))

    results = []
    count = 0
    for t in inr_pairs:
        pair = t.get("market") or t.get("pair") or t.get("ticker")
        # skip tiny-volume pairs to save API calls
        vol24 = safe_float(t.get("volume") or t.get("base_volume") or t.get("volume_24h") or 0)
        if vol24 < MIN_24H_VOL:
            continue

        # fetch 1m candles for this pair
        params = {"pair": pair, "interval": "1m", "limit": CANDLES_MINUTES}
        candles = fetch_json(CANDLES_URL, params=params)
        # older coinDCX endpoints sometimes return nested dict or list; try to handle gracefully
        parsed_candles = None
        if candles and isinstance(candles, dict):
            # sometimes they wrap candles in "data" or similar
            if "data" in candles and isinstance(candles["data"], list):
                parsed_candles = candles["data"]
            else:
                # fallback: convert to list if keys are timestamps
                try:
                    parsed_candles = list(candles.values())
                except:
                    parsed_candles = None
        elif candles and isinstance(candles, list):
            parsed_candles = candles

        scored = score_pair(pair, t, parsed_candles)
        if scored:
            results.append(scored)

        count += 1
        if limit_pairs and count >= limit_pairs:
            break
        # tiny sleep to be nice to API
        time.sleep(0.08)

    # sort by pump_score descending
    results.sort(key=lambda x: x["pump_score"], reverse=True)
    return results

def prepare_and_send(results):
    if not results:
        print("No results to show.")
        return

    # Pumping list = top PUMP_TOP_N with score >= threshold (say 40)
    pump_candidates = [r for r in results if r["pump_score"] >= 40.0]
    pump_candidates = pump_candidates[:PUMP_TOP_N]

    # Gems: choose up to GEMS_MAX from top results but prefer:
    # - vol_ratio >= VOL_SPIKE_MIN_RATIO
    # - rsi5 < 70
    # - vol24 smaller than SMALL_LIQUIDITY_THRESH (smaller = gem)
    gems = []
    for r in results:
        if len(gems) >= GEMS_MAX:
            break
        if r["vol_ratio"] >= VOL_SPIKE_MIN_RATIO and r["rsi5"] < 70 and r["vol24"] < SMALL_LIQUIDITY_THRESH:
            gems.append(r)

    # if not enough gems by strict filter, pick small volume top scorers
    i = 0
    while len(gems) < 3 and i < len(results):
        cand = results[i]
        if cand not in gems and cand["vol24"] < (SMALL_LIQUIDITY_THRESH*5):
            gems.append(cand)
        i += 1

    # Compose message
    lines = []
    lines.append("🔥 *GEMS* (3–5) — early, smaller-liquidity picks\n")
    if gems:
        for g in gems[:GEMS_MAX]:
            lines.append(f"{g['pair']} | Price: {g['last_price']} | 5m%: {g['price_pct_5m']}% | vol5m: {int(g['vol_5m'])} | vol_ratio: {g['vol_ratio']} | RSI5: {g['rsi5']} | Score: {g['pump_score']}")
    else:
        lines.append("None found matching gem criteria.")

    lines.append("\n🚀 *PUMPING COINS* — high probability list\n")
    if pump_candidates:
        for p in pump_candidates:
            lines.append(f"{p['pair']} | Price: {p['last_price']} | 5m%: {p['price_pct_5m']}% | vol5m: {int(p['vol_5m'])} | vol_ratio: {p['vol_ratio']} | RSI5: {p['rsi5']} | Score: {p['pump_score']}")
    else:
        lines.append("No high probability candidates right now.")

    msg = "\n".join(lines)
    print(msg)
    # Send to Telegram (Markdown)
    try:
        send_telegram_message(msg)
    except Exception as e:
        print("Telegram error:", e)

# ---------------- RUN ----------------
if __name__ == "__main__":
    print("Starting CoinDCX pump scanner (single run)")
    results = build_watchlist(limit_pairs=None, verbose=True)
    # optional: save to local CSV / file for backtest - user can add if needed
    prepare_and_send(results)
    print("Done.")
