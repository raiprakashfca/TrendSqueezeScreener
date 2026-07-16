// OI Monitor — app state, live stream wiring, and table rendering.
import { api, openStream, getKey, setKey } from "./api.js";
import { fmtNum, fmtAbbrev, fmtSigned, fmtStrike } from "./format.js";

const MOBILE_MAX = 900;

const state = {
  underlying: null,
  expiry: null,
  mode: "chain", // chain | oi
  focus: "both", // both | calls | puts
  showGreeks: false,
  unit: localStorage.getItem("oi_unit") || "indian",
  density: localStorage.getItem("oi_density") || "comfortable",
  theme: localStorage.getItem("oi_theme") || "dark",
  smartCollapse: false,
  windows: [60, 180, 300],
  snapshot: null,
  stream: null,
  recenter: true,
};

const $ = (id) => document.getElementById(id);
const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt !== undefined) n.textContent = txt;
  return n;
};
const isMobile = () => window.innerWidth <= MOBILE_MAX;

// ---- Column widths (px) ----
const W = { strike: 80, ltp: 78, iv: 54, oi: 94, vol: 66, delta: 54, gamma: 62, theta: 56, vega: 56, d: 82 };
const winLabel = (w) => (w % 60 === 0 ? `Δ${w / 60}m` : `Δ${w}s`);

// spec: how to render one cell for a given side quote
function cellSpec(id) {
  switch (id) {
    case "ltp": return { label: "LTP", w: W.ltp };
    case "iv": return { label: "IV", w: W.iv };
    case "oi": return { label: "OI", w: W.oi };
    case "vol": return { label: "Vol", w: W.vol };
    case "delta": return { label: "Δ", w: W.delta };
    case "gamma": return { label: "Γ", w: W.gamma };
    case "theta": return { label: "θ", w: W.theta };
    case "vega": return { label: "V", w: W.vega };
    default:
      if (id.startsWith("d")) return { label: winLabel(+id.slice(1)), w: W.d };
      return { label: id, w: 60 };
  }
}

// Natural (put-side, strike-on-left) order. The call side is this reversed, so
// whatever is FIRST here ends up adjacent to the strike on both sides.
function sideCols(mode) {
  if (mode === "oi") return ["oi", ...state.windows.map((w) => "d" + w), "vol"];
  const greeks = state.showGreeks ? ["delta", "gamma", "theta", "vega"] : [];
  return ["ltp", "iv", ...greeks, "oi", "vol"]; // LTP adjacent to the strike
}

// Build the ordered visual columns + group headers for the current layout.
function buildLayout() {
  const base = sideCols(state.mode); // natural call order (outward->in ends at ltp/last window)
  const mobile = isMobile();
  const cols = [];
  const push = (id, side) => cols.push({ id, side, ...cellSpec(id) });

  const callList = mobile ? base : [...base].reverse();
  const putList = base;

  if (mobile) {
    push("strike", "mid");
    if (state.focus !== "puts") callList.forEach((id) => push(id, "call"));
    if (state.focus !== "calls") putList.forEach((id) => push(id, "put"));
  } else {
    if (state.focus !== "puts") callList.forEach((id) => push(id, "call"));
    push("strike", "mid");
    if (state.focus !== "calls") putList.forEach((id) => push(id, "put"));
  }

  const template = cols.map((c) => (c.id === "strike" ? W.strike : c.w) + "px").join(" ");
  const nCall = cols.filter((c) => c.side === "call").length;
  const nPut = cols.filter((c) => c.side === "put").length;
  const groups = [];
  if (mobile) {
    groups.push({ label: "", side: "mid", span: 1 });
    if (nCall) groups.push({ label: "CALLS", side: "calls", span: nCall });
    if (nPut) groups.push({ label: "PUTS", side: "puts", span: nPut });
  } else {
    if (nCall) groups.push({ label: "CALLS", side: "calls", span: nCall });
    groups.push({ label: "", side: "mid", span: 1 });
    if (nPut) groups.push({ label: "PUTS", side: "puts", span: nPut });
  }
  return { cols, template, groups };
}

// ---- heatmap + acceleration ----
function heatClass(delta, oi) {
  if (delta === null || delta === undefined || delta === 0) return "";
  const pct = (Math.abs(delta) / Math.max(oi || 1, 1)) * 100;
  let b = 0;
  if (pct >= 6) b = 4; else if (pct >= 3) b = 3; else if (pct >= 1) b = 2; else if (pct >= 0.25) b = 1;
  if (b === 0) return "";
  return (delta > 0 ? "up-" : "dn-") + b;
}
function isAccel(q) {
  const d = q.oi_change || {};
  const r = (w) => (d[String(w)] == null ? null : d[String(w)] / w);
  const [a, b, c] = state.windows.map(r);
  if (a == null || b == null) return false;
  if (a > 0 && b > 0) return a > b && (c == null || b >= c);
  if (a < 0 && b < 0) return a < b && (c == null || b <= c);
  return false;
}

function quoteFor(row, side) {
  return side === "call" ? row.ce : row.pe;
}

function renderCell(colDef, row, maxOI) {
  const { id, side } = colDef;
  if (id === "strike") {
    const cell = el("div", "cell strike");
    cell.append(el("span", "", fmtStrike(row.strike)));
    if (state.snapshot?.summary?.atm_strike === row.strike) {
      cell.append(el("span", "strike-tag tag-atm", "ATM"));
    } else if (state.snapshot?.summary?.max_pain === row.strike) {
      cell.append(el("span", "strike-tag tag-mp", "MP"));
    }
    return cell;
  }
  const q = quoteFor(row, side);
  const spot = state.snapshot?.summary?.spot;
  const cell = el("div", "cell num");
  cell.classList.add(side === "call" ? "calls" : "puts");

  // ITM tint on the price-ish columns
  const itm = spot != null && ((side === "call" && row.strike < spot) || (side === "put" && row.strike > spot));
  if (itm && (id === "ltp" || id === "oi" || id === "iv")) cell.classList.add("itm");

  if (id === "ltp") {
    const v = q.ltp;
    cell.textContent = fmtNum(v, 2);
    if (q.prev_close != null && v != null) cell.classList.add(v >= q.prev_close ? "up" : "down");
  } else if (id === "iv") {
    cell.textContent = q.iv == null ? "–" : fmtNum(q.iv, 1) + "%";
    cell.classList.add("muted");
  } else if (id === "oi") {
    cell.classList.add("oi");
    const bar = el("div", "oi-bar");
    bar.style.width = maxOI ? Math.min(100, ((q.oi || 0) / maxOI) * 100) + "%" : "0";
    const val = el("span", "val", fmtAbbrev(q.oi, state.unit));
    cell.append(bar, val);
  } else if (id === "vol") {
    cell.textContent = fmtAbbrev(q.volume, state.unit);
    cell.classList.add("muted");
  } else if (id === "delta") {
    cell.textContent = fmtNum(q.greeks?.delta, 2);
  } else if (id === "gamma") {
    cell.textContent = fmtNum(q.greeks?.gamma, 4);
  } else if (id === "theta") {
    cell.textContent = fmtNum(q.greeks?.theta, 1);
  } else if (id === "vega") {
    cell.textContent = fmtNum(q.greeks?.vega, 1);
  } else if (id.startsWith("d")) {
    const w = id.slice(1);
    const delta = (q.oi_change || {})[w];
    cell.classList.add("hm");
    cell.textContent = fmtSigned(delta, state.unit);
    const hc = heatClass(delta, q.oi);
    if (hc) cell.classList.add(hc);
    if (delta > 0) cell.classList.add("up"); else if (delta < 0) cell.classList.add("down");
    if (id === "d" + state.windows[0] && isAccel(q)) cell.classList.add("accel");
  }
  return cell;
}

function visibleRows(snap) {
  if (!state.smartCollapse) return snap.rows;
  return snap.rows.filter((r) => {
    const atm = snap.summary?.atm_strike;
    if (r.strike === atm) return true;
    const active = (q) => (q.oi || 0) > 20000 || state.windows.some((w) => Math.abs((q.oi_change || {})[String(w)] || 0) > 1000);
    return active(r.ce) || active(r.pe);
  });
}

function render() {
  const snap = state.snapshot;
  const grid = $("grid");
  const empty = $("emptyState");
  if (!snap || !snap.rows || !snap.rows.length) {
    grid.innerHTML = "";
    empty.hidden = false;
    empty.textContent = snap?.error ? `Error: ${snap.error}` : "Loading option chain…";
    return;
  }
  empty.hidden = true;
  const { cols, template, groups } = buildLayout();
  const rows = visibleRows(snap);
  const maxCallOI = Math.max(1, ...rows.map((r) => r.ce.oi || 0));
  const maxPutOI = Math.max(1, ...rows.map((r) => r.pe.oi || 0));

  const frag = document.createDocumentFragment();

  // group header
  const gh = el("div", "row group-head");
  gh.style.gridTemplateColumns = template;
  groups.forEach((g) => {
    const c = el("div", "gh " + (g.side === "calls" ? "calls" : g.side === "puts" ? "puts" : "mid"), g.label);
    c.style.gridColumn = `span ${g.span}`;
    gh.append(c);
  });
  frag.append(gh);

  // column header
  const ch = el("div", "row col-head");
  ch.style.gridTemplateColumns = template;
  cols.forEach((c) => {
    const cell = el("div", "cell" + (c.id === "strike" ? " strike" : ""), c.id === "strike" ? "Strike" : c.label);
    ch.append(cell);
  });
  frag.append(ch);

  let atmRowEl = null;
  const sum = snap.summary || {};
  rows.forEach((row) => {
    const r = el("div", "row");
    r.style.gridTemplateColumns = template;
    // ATM (gold) wins; otherwise mark the max-OTM-OI resistance/support rows.
    if (sum.atm_strike === row.strike) {
      r.classList.add("atm");
      atmRowEl = r;
    } else if (sum.max_call_oi_strike === row.strike) {
      r.classList.add("hl-call");
    } else if (sum.max_put_oi_strike === row.strike) {
      r.classList.add("hl-put");
    }
    cols.forEach((c) => r.append(renderCell(c, row, c.side === "call" ? maxCallOI : maxPutOI)));
    frag.append(r);
  });

  grid.innerHTML = "";
  grid.append(frag);
  // Pin the column header directly beneath the (already-sticky) group header,
  // measured live so it stays aligned across density / font changes.
  ch.style.top = gh.offsetHeight + "px";
  positionStickyStrike();

  if (state.recenter && atmRowEl) {
    centerOn(atmRowEl);
    state.recenter = false;
  }
}

function positionStickyStrike() {
  // On mobile the strike is the first (frozen) column -> pin left:0.
  // On desktop it sits naturally in the center; no pinning needed.
  const wrap = $("tableWrap");
  const left = isMobile() ? 0 : null;
  wrap.querySelectorAll(".cell.strike").forEach((c) => {
    c.style.left = left === null ? "" : left + "px";
    c.style.position = left === null ? "" : "sticky";
  });
}

function centerOn(rowEl) {
  const wrap = $("tableWrap");
  const top = rowEl.offsetTop - wrap.clientHeight / 2 + rowEl.offsetHeight / 2;
  wrap.scrollTo({ top: Math.max(0, top), behavior: "smooth" });
}

function updateSummary() {
  const s = state.snapshot?.summary || {};
  const top = $("summaryTop");
  const bottom = $("summaryBottom");
  const stat = (k, v, cls = "") => {
    const d = el("div", "stat");
    d.append(el("span", "k", k), el("span", "v " + cls, v));
    return d;
  };
  top.innerHTML = "";
  top.append(
    stat("Spot", s.spot == null ? "–" : fmtNum(s.spot, 2), "big"),
    stat("ATM", s.atm_strike == null ? "–" : fmtStrike(s.atm_strike)),
    stat("Updated", state.snapshot ? new Date(state.snapshot.ts * 1000).toLocaleTimeString("en-IN") : "–")
  );
  bottom.innerHTML = "";
  const pcrCls = s.pcr == null ? "" : s.pcr >= 1 ? "up" : "down";
  bottom.append(
    stat("PCR", s.pcr == null ? "–" : fmtNum(s.pcr, 2), pcrCls),
    stat("Max Pain", s.max_pain == null ? "–" : fmtStrike(s.max_pain)),
    stat("Total CE OI", fmtAbbrev(s.total_ce_oi, state.unit)),
    stat("Total PE OI", fmtAbbrev(s.total_pe_oi, state.unit))
  );
}

function onSnapshot(snap) {
  state.snapshot = snap;
  setConn(snap.stale ? "stale" : "live");
  updateSummary();
  render();
}

function setConn(status) {
  const conn = $("conn");
  conn.className = "conn " + status;
  const txt = { live: "Live", stale: "Stale", down: "Reconnecting", "": "…" }[status] || status;
  conn.querySelector(".conn-text").textContent = txt;
}

// ---- stream lifecycle ----
function restart() {
  if (state.stream) state.stream.close();
  if (!state.underlying || !state.expiry) return;
  state.recenter = true;
  state.snapshot = null;
  $("emptyState").hidden = false;
  $("emptyState").textContent = "Loading option chain…";
  $("grid").innerHTML = "";
  setConn("");
  state.stream = openStream(state.underlying, state.expiry, {
    onSnapshot,
    onStatus: (st) => setConn(st === "live" ? (state.snapshot?.stale ? "stale" : "live") : st),
  });
}

async function loadExpiries() {
  const sel = $("expirySel");
  sel.innerHTML = "<option>…</option>";
  try {
    const { expiries } = await api.expiries(state.underlying);
    sel.innerHTML = "";
    (expiries || []).forEach((e, i) => {
      const o = el("option", "", e);
      o.value = e;
      sel.append(o);
    });
    state.expiry = expiries && expiries[0];
    restart();
  } catch (e) {
    if (e.code === 401) return promptKey();
    sel.innerHTML = "<option>error</option>";
  }
}

// ---- controls ----
function wireControls() {
  $("underlyingSel").addEventListener("change", (e) => {
    state.underlying = e.target.value;
    loadExpiries();
  });
  $("expirySel").addEventListener("change", (e) => {
    state.expiry = e.target.value;
    restart();
  });
  document.querySelectorAll("[data-mode]").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("[data-mode]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.mode = b.dataset.mode;
      $("greeksToggle").style.display = state.mode === "chain" ? "" : "none";
      state.recenter = true;
      render();
    })
  );
  document.querySelectorAll("[data-focus]").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll("[data-focus]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.focus = b.dataset.focus;
      render();
    })
  );
  $("greeksToggle").addEventListener("click", () => {
    state.showGreeks = !state.showGreeks;
    $("greeksToggle").classList.toggle("active", state.showGreeks);
    render();
  });
  $("jumpAtm").addEventListener("click", () => {
    const atm = $("grid").querySelector(".row.atm");
    if (atm) centerOn(atm);
  });
  $("tableWrap").addEventListener("scroll", () => {
    const atm = $("grid").querySelector(".row.atm");
    if (!atm) return;
    const wrap = $("tableWrap");
    const rel = atm.offsetTop - wrap.scrollTop;
    $("jumpAtm").hidden = rel > 40 && rel < wrap.clientHeight - 40;
  });

  // settings
  $("settingsBtn").addEventListener("click", () => ($("settingsSheet").hidden = false));
  $("settingsClose").addEventListener("click", () => ($("settingsSheet").hidden = true));
  $("settingsSheet").addEventListener("click", (e) => {
    if (e.target.id === "settingsSheet") e.target.hidden = true;
  });
  segWire("unitSeg", "unit", (v) => {
    state.unit = v; localStorage.setItem("oi_unit", v); updateSummary(); render();
  });
  segWire("densitySeg", "density", (v) => {
    state.density = v; localStorage.setItem("oi_density", v);
    document.documentElement.setAttribute("data-density", v);
  });
  segWire("themeSeg", "theme", (v) => {
    state.theme = v; localStorage.setItem("oi_theme", v);
    document.documentElement.setAttribute("data-theme", v);
  });
  $("smartCollapse").addEventListener("change", (e) => {
    state.smartCollapse = e.target.checked; render();
  });

  window.addEventListener("resize", debounce(render, 150));
  $("keySubmit").addEventListener("click", submitKey);
  $("keyInput").addEventListener("keydown", (e) => e.key === "Enter" && submitKey());
}

function segWire(id, attr, cb) {
  const box = $(id);
  if (!box) return;
  box.querySelectorAll(".seg").forEach((b) =>
    b.addEventListener("click", () => {
      box.querySelectorAll(".seg").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      cb(b.dataset[attr]);
    })
  );
}

function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

// ---- access key ----
function promptKey() {
  $("keyPrompt").hidden = false;
}
function submitKey() {
  const k = $("keyInput").value.trim();
  setKey(k);
  $("keyError").hidden = true;
  init(true).catch(() => ($("keyError").hidden = false));
}

// ---- init ----
async function init(afterKey = false) {
  document.documentElement.setAttribute("data-theme", state.theme);
  document.documentElement.setAttribute("data-density", state.density);
  syncSeg("themeSeg", "theme", state.theme);
  syncSeg("densitySeg", "density", state.density);
  syncSeg("unitSeg", "unit", state.unit);

  const cfg = await api.config();
  state.windows = cfg.windows || [60, 180, 300];
  const badge = $("sourceBadge");
  badge.textContent = cfg.source === "live" ? "LIVE" : "MOCK";
  badge.className = "badge " + (cfg.source === "live" ? "badge-live" : "badge-mock");

  if (cfg.gated && !getKey() && !afterKey) return promptKey();

  try {
    const unds = await api.underlyings();
    $("keyPrompt").hidden = true;
    const sel = $("underlyingSel");
    sel.innerHTML = "";
    unds.forEach((u) => {
      const o = el("option", "", u.label);
      o.value = u.key;
      sel.append(o);
    });
    state.underlying = unds[0]?.key;
    await loadExpiries();
  } catch (e) {
    if (e.code === 401) return promptKey();
    throw e;
  }
}

function syncSeg(id, attr, val) {
  const box = $(id);
  if (!box) return;
  box.querySelectorAll(".seg").forEach((b) => b.classList.toggle("active", b.dataset[attr] === val));
}

wireControls();
init().catch((e) => {
  $("emptyState").textContent = "Failed to start: " + e.message;
});
