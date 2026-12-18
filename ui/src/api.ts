// Typed client for the local filmsim API (engine/filmsim/server.py).

export interface ScanParams {
  scanner: string;
  inversion: "fixed" | "auto";
  auto_exposure: boolean;
  exposure_ev: number;
  wb_kelvin: number;
  tint: number;
  contrast: number;
  saturation: number;
  black_point: number;
  blur_um: number;
}

export interface Settings {
  stock: string;
  film_format: string;
  engine: "physical" | "spectral";
  exposure_ev: number;
  ei: number | null;
  lens_filter: string;
  auto_meter: boolean;
  highlight_boost: number;
  halation: number;
  halation_size: number;
  halation_threshold: number;
  halation_color: string;
  halation_layers: number[] | null;
  bloom: number;
  push: number;
  grain: "true" | "fast" | "off";
  seed: number;
  gate_weave: number;
  flicker: number;
  video_fps: number;
  scan: ScanParams;
}

export interface StockInfo {
  id: string;
  name: string;
  kind: string;
  box_speed: number;
  balance_kelvin: number;
  notes: string;
}

export interface Info {
  device: string;
  device_name: string;
  stocks: StockInfo[];
  formats: string[];
  filters: Record<string, string[]>; // by stock kind
  scanners: string[];
  halation_colors: string[];
  defaults: Settings;
}

export interface ImageEntry {
  name: string;
  path: string;
  raw: boolean;
  video?: boolean;
  size: number;
  stock: string | null;
}

export interface Listing {
  path: string;
  parent: string | null;
  dirs: { name: string; path: string }[];
  images: ImageEntry[];
  roots: { name: string; path: string }[];
}

export type View = "positive" | "negative" | "digital";

export interface VideoInfo {
  width: number;
  height: number;
  fps: number;
  duration: number;
  frames: number;
  audio_codec: string | null;
  hdr: boolean;
  default_time: number;
}

export interface VideoOptions {
  codec: "h264" | "prores";
  grain: "fast" | "true" | "off";
}

export interface PreviewMeta {
  timings: Record<string, number>;
  width: number;
  height: number;
  full_width: number;
  full_height: number;
  notes: string[];
  time?: number;
}

export interface LoupeMeta {
  x0: number;
  y0: number;
  size: number;
  zoom: number;
  pixel_um: number;
}

export interface Job {
  id: number;
  path: string;
  name: string;
  output_dir: string;
  file_type: string;
  quality: number;
  long_edge: number | null;
  video_codec: string;
  video_grain: string;
  state: "queued" | "running" | "done" | "error" | "cancelled";
  stage: string;
  progress: number;
  output: string | null;
  error: string | null;
}

export interface OutputOptions {
  dir: string | null;
  type: "jpg" | "tiff" | "png";
  quality: number;
  long_edge: number | null;
  video?: VideoOptions;
}

declare global {
  interface Window {
    __FILMSIM_TOKEN__?: string;
  }
}

const TOKEN: string = window.__FILMSIM_TOKEN__ ?? (import.meta.env.VITE_FILMSIM_TOKEN as string | undefined) ?? "dev";

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const res = await fetch(url, {
    method,
    headers: { "X-Filmsim-Token": TOKEN, ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`${method} ${url}: ${res.status} ${await res.text()}`);
  return (await res.json()) as T;
}

// Previews are superseded per channel; the session id keeps page reloads independent.
const SESSION = Math.random().toString(36).slice(2, 10);

const q = (params: Record<string, string>) => new URLSearchParams({ ...params, t: TOKEN }).toString();

export const api = {
  info: () => call<Info>("GET", "/api/info"),
  browse: (path?: string) => call<Listing>("GET", `/api/browse?${q(path ? { path } : {})}`),
  thumbUrl: (path: string) => `/api/thumb?${q({ path })}`,
  videoInfo: (path: string) => call<VideoInfo>("GET", `/api/video_info?${q({ path })}`),
  outputUrl: (path: string) => `/api/output?${q({ path })}`,
  getSettings: (path: string) => call<{ settings: Settings; saved: boolean }>("GET", `/api/settings?${q({ path })}`),
  saveSettings: (path: string, settings: Settings) => call("PUT", "/api/settings", { path, settings }),
  resetSettings: (path: string) => call("DELETE", `/api/settings?${q({ path })}`),
  jobs: () => call<{ jobs: Job[] }>("GET", "/api/jobs"),
  render: (items: { path: string; settings: Settings }[], output: OutputOptions) =>
    call<{ jobs: Job[] }>("POST", "/api/render", { items, output }),
  cancelJob: (id: number) => call("POST", `/api/jobs/${id}/cancel`),
  clearJobs: () => call("POST", "/api/jobs/clear"),

  /** Returns null when the server skipped the request because a newer one superseded it. */
  async preview(
    path: string,
    settings: Settings,
    view: View,
    seq: number,
    t?: number,
    longEdge = 1800,
  ): Promise<{ url: string; meta: PreviewMeta } | null> {
    const res = await fetch("/api/preview", {
      method: "POST",
      headers: { "X-Filmsim-Token": TOKEN, "Content-Type": "application/json" },
      body: JSON.stringify({ path, settings, view, seq, t, channel: `${SESSION}:${view}`, long_edge: longEdge }),
    });
    if (res.status === 204) return null;
    if (!res.ok) throw new Error(`preview: ${res.status} ${await res.text()}`);
    const meta = JSON.parse(res.headers.get("X-Meta") ?? "{}") as PreviewMeta;
    return { url: URL.createObjectURL(await res.blob()), meta };
  },

  async loupe(path: string, settings: Settings, cx: number, cy: number, size: number, zoom: number, t?: number) {
    const res = await fetch("/api/loupe", {
      method: "POST",
      headers: { "X-Filmsim-Token": TOKEN, "Content-Type": "application/json" },
      body: JSON.stringify({ path, settings, cx, cy, size, zoom, t }),
    });
    if (!res.ok) throw new Error(`loupe: ${res.status} ${await res.text()}`);
    const meta = JSON.parse(res.headers.get("X-Meta") ?? "{}") as LoupeMeta;
    return { url: URL.createObjectURL(await res.blob()), meta };
  },
};
