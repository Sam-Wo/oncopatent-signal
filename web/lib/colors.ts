// Colour system. Categorical hues are assigned to an entity (cluster id, modality key) and
// never to a rank, so filtering never repaints the survivors.

export type RGBA = [number, number, number, number];

export const INK = "#16181d";
export const MUTED = "#6b6f76";
export const NOISE: RGBA = [176, 178, 182, 150];
export const MISSING: RGBA = [190, 192, 196, 160];

// Validated 8-hue categorical order (light surface).
export const CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"];
// Clusters can outnumber 8; the extension hues are deliberately muted. Identity on the map is
// carried by the centroid labels and the tooltip, colour only groups points visually.
const CLUSTER_HUES = [...CATEGORICAL, "#7a5c3e", "#3d8ea8", "#9b8f2e", "#8a5aa8", "#5f6b7a", "#c46a3a"];

export const MODALITY_COLORS: Record<string, string> = {
  small_molecule: "#2a78d6",
  mab: "#1baf7a",
  adc: "#eb6834",
  bispecific: "#6250d6",
  car_t: "#e87ba4",
  cell_therapy: "#eda100",
  vaccine: "#008300",
  rna: "#e34948",
  radioligand: "#7a5c3e",
  other: "#8c8f94",
  unknown: "#b0b2b6",
};

// Sequential blue ramp (100 -> 700) for development score.
export const SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];

// Diverging SHAP poles: raises likelihood (warm) vs lowers (cool).
export const SHAP_UP = "#d4483f";
export const SHAP_DOWN = "#2a78d6";

export function hexToRgba(hex: string, a = 255): RGBA {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16), a];
}

export function clusterColor(id: number | null | undefined): string {
  if (id === null || id === undefined || id < 0) return "#b0b2b6";
  return CLUSTER_HUES[id % CLUSTER_HUES.length];
}

export function modalityColor(key: string | null | undefined): string {
  return MODALITY_COLORS[key ?? "unknown"] ?? MODALITY_COLORS.other;
}

function lerp(a: number, b: number, t: number) {
  return a + (b - a) * t;
}

/** Continuous sequential colour for t in [0, 1]. */
export function seqColor(t: number, ramp = SEQ_BLUE): RGBA {
  const x = Math.max(0, Math.min(1, t)) * (ramp.length - 1);
  const i = Math.min(ramp.length - 2, Math.floor(x));
  const a = hexToRgba(ramp[i]);
  const b = hexToRgba(ramp[i + 1]);
  const f = x - i;
  return [Math.round(lerp(a[0], b[0], f)), Math.round(lerp(a[1], b[1], f)), Math.round(lerp(a[2], b[2], f)), 255];
}

export function rgbaCss(c: RGBA): string {
  return `rgba(${c[0]},${c[1]},${c[2]},${(c[3] / 255).toFixed(3)})`;
}
