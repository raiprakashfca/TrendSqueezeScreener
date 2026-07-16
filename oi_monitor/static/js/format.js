// Number formatting helpers (Indian K/L/Cr and international K/M).

export function fmtNum(v, dp = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return v.toLocaleString("en-IN", { minimumFractionDigits: dp, maximumFractionDigits: dp });
}

export function fmtAbbrev(v, unit = "indian") {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  const n = Math.abs(v);
  const sign = v < 0 ? "-" : "";
  let out;
  if (unit === "indian") {
    if (n >= 1e7) out = (n / 1e7).toFixed(2) + "Cr";
    else if (n >= 1e5) out = (n / 1e5).toFixed(2) + "L";
    else if (n >= 1e3) out = (n / 1e3).toFixed(1) + "K";
    else out = String(Math.round(n));
  } else {
    if (n >= 1e9) out = (n / 1e9).toFixed(2) + "B";
    else if (n >= 1e6) out = (n / 1e6).toFixed(2) + "M";
    else if (n >= 1e3) out = (n / 1e3).toFixed(1) + "K";
    else out = String(Math.round(n));
  }
  return sign + out;
}

// Signed abbreviation for OI-change cells: "+3.1L" / "−90K" (true minus).
export function fmtSigned(v, unit = "indian") {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (v === 0) return "0";
  const body = fmtAbbrev(Math.abs(v), unit);
  return (v > 0 ? "+" : "−") + body;
}

export function fmtPct(v, dp = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(dp) + "%";
}

export function fmtStrike(v) {
  if (v === null || v === undefined) return "–";
  return v.toLocaleString("en-IN", { maximumFractionDigits: 0 });
}
