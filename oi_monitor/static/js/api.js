// Thin client for the backend REST + SSE endpoints, with access-key handling.

const KEY_STORAGE = "oi_access_key";

export function getKey() {
  return localStorage.getItem(KEY_STORAGE) || "";
}
export function setKey(k) {
  localStorage.setItem(KEY_STORAGE, k || "");
}

function authHeaders() {
  const k = getKey();
  return k ? { "X-App-Key": k } : {};
}

async function getJSON(url) {
  const res = await fetch(url, { headers: authHeaders() });
  if (res.status === 401) {
    const err = new Error("unauthorized");
    err.code = 401;
    throw err;
  }
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export const api = {
  config: () => getJSON("/api/config"),
  underlyings: () => getJSON("/api/underlyings"),
  expiries: (underlying) =>
    getJSON(`/api/expiries?underlying=${encodeURIComponent(underlying)}`),
  chainOnce: (underlying, expiry) =>
    getJSON(
      `/api/chain?underlying=${encodeURIComponent(underlying)}&expiry=${encodeURIComponent(expiry)}`
    ),
};

// Open an SSE stream. Returns an object with .close(). Auto-reconnects on error.
export function openStream(underlying, expiry, { onSnapshot, onStatus }) {
  let es = null;
  let closed = false;
  let backoff = 2000; // grows to a cap so a persistent failure stops hammering
  const MAX_BACKOFF = 30000;

  function connect() {
    if (closed) return;
    const key = getKey();
    const params = new URLSearchParams({ underlying, expiry });
    if (key) params.set("key", key); // EventSource can't set headers
    es = new EventSource(`/api/stream?${params.toString()}`);

    es.onopen = () => {
      backoff = 2000; // healthy connection resets the backoff
      onStatus && onStatus("live");
    };
    es.onmessage = (e) => {
      if (!e.data) return;
      try {
        onSnapshot && onSnapshot(JSON.parse(e.data));
      } catch (_) {
        /* ignore malformed frame */
      }
    };
    es.onerror = () => {
      onStatus && onStatus("down");
      es.close();
      if (closed) return;
      setTimeout(connect, backoff);
      backoff = Math.min(MAX_BACKOFF, Math.round(backoff * 1.8));
    };
  }

  connect();
  return {
    close() {
      closed = true;
      if (es) es.close();
    },
  };
}
