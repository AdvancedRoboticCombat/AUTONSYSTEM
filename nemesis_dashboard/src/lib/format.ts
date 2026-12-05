// Numbers as the page writes them. Anything unknown is a dash.

export const DASH = "—";

type Maybe = number | null | undefined;

const known = (v: Maybe): v is number => typeof v === "number" && Number.isFinite(v);

/** 8200 -> "8,200"; 9.84 with 1 digit -> "9.8" */
export function num(v: Maybe, digits = 0): string {
  if (!known(v)) return DASH;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** "+6.1", "−2.0" */
export function signed(v: Maybe, digits = 1): string {
  if (!known(v)) return DASH;
  const text = Math.abs(v).toFixed(digits);
  return `${v < 0 && Number(text) !== 0 ? "−" : "+"}${text}`;
}

/** "9.8 ft"; just the dash when unknown */
export function withUnit(v: Maybe, unit: string, digits = 0): string {
  return known(v) ? `${num(v, digits)} ${unit}` : DASH;
}

/** 134 -> "2:14" */
export function minutes(seconds: Maybe): string {
  if (!known(seconds)) return DASH;
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** 33 -> "33 ms", 2100 -> "2.1 s", 184000 -> "3:04" */
export function age(ms: Maybe): string {
  if (!known(ms)) return DASH;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 100_000) return `${(ms / 1000).toFixed(1)} s`;
  return minutes(ms / 1000);
}
