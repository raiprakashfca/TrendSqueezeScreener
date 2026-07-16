# OI Monitor — Live Option Chain + Rolling OI‑Change Dashboard

A mobile‑friendly web app for the NSE/BSE option chain with two modes:

- **Option Chain** — Calls · Strike · Puts with LTP, IV, OI (with volume) and, on a
  toggle, the Greeks (Δ Γ θ V), all side by side around the ATM strike.
- **OI Monitor** — live OI plus **rolling** OI change over **1‑minute, 3‑minute and
  5‑minute** windows in separate columns, colour‑coded green (build‑up) / red
  (unwinding). The change is `OI(now) − OI(now − N)` — the incremental move over
  each window, **not** cumulative since open.

Data comes from the **Dhan** Option Chain API. Runs fully offline against a
built‑in simulator when no credentials are set, so you can try it immediately.

![Option chain](../docs/oi-monitor-chain.png)

## Features

- Calls/Strike/Puts layout with the strike frozen; auto‑centres on ATM, "Jump to ATM".
- OI‑change **diverging heatmap** (intensity = % of that strike's OI) + an
  "acceleration" cue when a build is speeding up (1m rate > 3m rate > 5m rate).
- Summary bars: **Spot, ATM, PCR, Max Pain, total CE/PE OI**.
- Mobile: frozen strike column + horizontal scroll, Calls/Puts focus toggle,
  density toggle, dark/light themes, Indian (K/L/Cr) or international (K/M) numbers.
- "Only active strikes" filter to hide quiet strikes.
- Live updates via Server‑Sent Events; auto‑reconnect.
- Optional access‑key gate for public hosting.

## Quick start (local, no credentials — simulated data)

```bash
cd oi_monitor
pip install -r requirements.txt
USE_MOCK=true uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```

## Run with live Dhan data

1. In Dhan: **web.dhan.co → Profile → DhanHQ Trading APIs** → generate an
   **access token** and note your **client id**.
2. Create `oi_monitor/.env` from the template and fill it in:
   ```bash
   cp .env.example .env
   # edit .env:
   #   DHAN_ACCESS_TOKEN=...
   #   DHAN_CLIENT_ID=...
   #   USE_MOCK=false
   ```
3. Run:
   ```bash
   uvicorn app.main:app --port 8000
   ```

The OI‑change columns need history to fill: the 1‑minute column is meaningful
after ~1 min of live ticks, 3‑min after ~3 min, 5‑min after ~5 min. Until then
they show `–`. Live data only moves during market hours (**09:15–15:30 IST**).

## Deploy (hosted, open from anywhere)

The repo ships a `Dockerfile` and `render.yaml` for **Render**:

1. Push this repo to GitHub.
2. Render → **New → Blueprint** → select the repo. (If the Blueprint picker only
   sees the repo root, either copy `oi_monitor/render.yaml` to the root, or use
   **New → Web Service** with **Root Directory = `oi_monitor`** and **Runtime =
   Docker**.)
3. In the service's **Environment** tab set:
   - `DHAN_ACCESS_TOKEN`, `DHAN_CLIENT_ID`
   - `USE_MOCK=false`
   - `APP_ACCESS_KEY` — **set this** for a public URL; the UI will ask for it once
     and remember it. Without it, anyone with the link can use your Dhan quota.
4. Deploy, then open the URL on your phone and add it to your home screen.

Any Docker host works the same way (Fly.io, Railway, a VPS): build the image,
pass the env vars, expose `$PORT`.

**Hostinger / any VPS with your own domain + HTTPS:** see
[`HOSTINGER.md`](./HOSTINGER.md) and the ready-made stack in
[`deploy/`](./deploy) (`docker compose up -d` with Caddy auto-TLS). Note: this is
a Python server app, so it needs a **VPS**, not Hostinger shared/web hosting.

> **Note on free tiers & in‑memory history:** OI history is kept in memory, so a
> restart/spin‑down re‑warms the windows. Free hosts that sleep on inactivity will
> reset history when they wake — fine for spot checks; use a paid always‑on plan
> (or a keep‑alive ping) if you want uninterrupted 5‑minute windows.

## Configuration (env vars)

| Var | Default | Meaning |
|---|---|---|
| `DHAN_ACCESS_TOKEN` | – | Dhan API access token |
| `DHAN_CLIENT_ID` | – | Dhan client id |
| `USE_MOCK` | `false` | `true` = simulator; also auto‑on if creds missing |
| `APP_ACCESS_KEY` | – | If set, gates the UI/API behind this key |
| `POLL_INTERVAL_SECONDS` | `3` | Seconds between Dhan calls per underlying (≥3) |
| `OI_RETENTION_SECONDS` | `480` | OI history kept per strike (must exceed 300) |
| `PORT` | `8000` | Server port (hosts set this) |

## How it works

```
Dhan API ──▶ DhanProvider ──▶ ChainService (poller)
                                 │  ├─ OIStore  (rolling 1m/3m/5m deltas)
                                 │  └─ snapshot (LTP, greeks, OI, PCR, max‑pain)
                                 ▼
                      REST /api/chain  +  SSE /api/stream ──▶ browser UI
```

- **Rate limit:** Dhan allows one option‑chain request per 3 s per unique
  underlying/expiry; the client enforces per‑key spacing and the poller only
  polls chains that have a live viewer.
- **OI is not cumulative:** a fall is genuine unwinding, so history is never reset
  on a decrease — only when OI is missing/≤0 (feed not ready / contract roll).

## Testing

```bash
cd oi_monitor
python -m pytest -q          # engine + parsing + API (uses the simulator)
```

The rolling‑delta engine (`app/oi_engine.py`) is pure and fully unit‑tested,
including warm‑up behaviour, unwinding, retention trimming and multi‑window deltas.

## Extending

- **Add an underlying:** append to `app/underlyings.py` with its Dhan
  `security_id` + `segment` (find IDs in Dhan's instrument master CSV:
  `https://images.dhan.co/api-data/api-scrip-master-detailed.csv`).
- **Change windows:** set `oi_windows` in `app/config.py` (e.g. `(60, 300, 900)`).
- The Dhan response parser (`app/dhan_client.py`) is deliberately defensive; if a
  live field name differs from the assumed schema, adjust `_parse_side` there.
