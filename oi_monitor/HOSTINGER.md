# Hosting OI Monitor on Hostinger

**Read this first.** OI Monitor is a **Python server application** — it runs a
FastAPI process with a background poller and a live Server-Sent-Events stream. It
is *not* a static site or a PHP app, so **it does not run on Hostinger shared /
web hosting** (Premium, Business, Cloud "web hosting" via hPanel). Those plans
serve files; they can't keep a Python server + background loop running.

Pick your situation:

| You have… | Do this |
|---|---|
| **Hostinger VPS (KVM)** | **Path A** below — runs the app directly with HTTPS. ✅ Recommended |
| **Hostinger shared / web hosting only** | **Path B** — point your Hostinger domain at a host that runs the app. |

---

## Path A — Hostinger VPS (recommended)

You'll get `https://your-domain` serving the app, with automatic TLS. Total time
~15 minutes.

### 1. Point your domain at the VPS
In **hPanel → Domains → DNS / Nameservers** (or your DNS provider), add an
**A record**:

```
Type: A     Name: oi   (or @ for the root domain)     Value: <your VPS IP>
```

So `oi.yourdomain.com` → your VPS IP. DNS can take a few minutes to propagate.

### 2. SSH into the VPS and install Docker
From **hPanel → VPS → your server** get the IP and root password (or use your SSH key), then:

```bash
ssh root@<your VPS IP>

# Install Docker Engine + Compose plugin (Ubuntu/Debian)
curl -fsSL https://get.docker.com | sh
```

### 3. Get the code onto the VPS
```bash
git clone https://github.com/raiprakashfca/TrendSqueezeScreener.git
cd TrendSqueezeScreener/oi_monitor/deploy
```
> Using the feature branch until it's merged:
> `git checkout claude/peaceful-maxwell-x8e21d`

### 4. Configure
```bash
cp .env.example .env
nano .env      # fill in the values below
```
Set:
- `DOMAIN` — e.g. `oi.yourdomain.com` (must match the A record from step 1)
- `ACME_EMAIL` — your email (for Let's Encrypt)
- `DHAN_ACCESS_TOKEN`, `DHAN_CLIENT_ID` — from web.dhan.co → DhanHQ Trading APIs
- `APP_ACCESS_KEY` — a long random string (gates the public URL)
- `USE_MOCK=false`

### 5. Open the firewall for web traffic
```bash
# ufw (skip if you use hPanel's firewall — open 80 & 443 there instead)
ufw allow 80 && ufw allow 443 && ufw allow OpenSSH && ufw --force enable
```

### 6. Launch
```bash
docker compose up -d --build
```
Caddy fetches a certificate automatically. Open **https://your-domain**, enter
your access key, and you're live. Check logs any time with:
```bash
docker compose logs -f
```

### Updating later
```bash
cd TrendSqueezeScreener && git pull
cd oi_monitor/deploy && docker compose up -d --build
```

### If you prefer no Docker (uvicorn + systemd + nginx)
<details><summary>Expand</summary>

```bash
apt update && apt install -y python3-venv nginx certbot python3-certbot-nginx
cd /opt && git clone https://github.com/raiprakashfca/TrendSqueezeScreener.git
cd TrendSqueezeScreener/oi_monitor
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env && nano .env        # DHAN_*, APP_ACCESS_KEY, USE_MOCK=false
```

`/etc/systemd/system/oimonitor.service`:
```ini
[Unit]
Description=OI Monitor
After=network.target
[Service]
WorkingDirectory=/opt/TrendSqueezeScreener/oi_monitor
EnvironmentFile=/opt/TrendSqueezeScreener/oi_monitor/.env
ExecStart=/opt/TrendSqueezeScreener/oi_monitor/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
Restart=always
[Install]
WantedBy=multi-user.target
```

`/etc/nginx/sites-available/oimonitor` (SSE needs buffering off):
```nginx
server {
    server_name oi.yourdomain.com;
    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header Connection "";
        proxy_buffering off;          # required for the live SSE stream
        proxy_read_timeout 3600s;
    }
}
```
```bash
systemctl enable --now oimonitor
ln -s /etc/nginx/sites-available/oimonitor /etc/nginx/sites-enabled/
nginx -t && systemctl reload nginx
certbot --nginx -d oi.yourdomain.com     # adds HTTPS
```
</details>

---

## Path B — You only have Hostinger shared / web hosting

The app can't run there, but your **Hostinger domain can still be its address.**
Two clean options:

**B1 — Run the app on a host that supports it, point the domain at it (cheapest, no VPS).**
Deploy to Render/Railway/Fly using the included `render.yaml` / `Dockerfile`
(see `README.md`), then in **hPanel → DNS** add a record for a subdomain pointing
at that host:
- Most hosts give you a `something.onrender.com` target → add a **CNAME**:
  `Name: oi  →  Value: your-app.onrender.com`, and add the custom domain in the
  host's dashboard so it issues TLS for `oi.yourdomain.com`.

**B2 — Upgrade to a Hostinger VPS** (KVM plans are inexpensive) and follow Path A.

> Why not shared hosting directly? It has no way to keep a long-running Python
> process alive, no background workers, and proxies buffer responses — which
> breaks the live OI stream. This isn't a Hostinger limitation specifically; it's
> true of essentially all shared/PHP hosting.

---

## Notes
- **Your Dhan token stays on the server** — it's never sent to the browser.
- **Keep `APP_ACCESS_KEY` set** on any public URL.
- **OI history is in memory**: a container/app restart re-warms the 1/3/5-min
  windows (a couple of minutes). `restart: unless-stopped` keeps it running
  otherwise, so on a VPS it stays warm all session.
- Live data only moves during market hours (**09:15–15:30 IST**).
