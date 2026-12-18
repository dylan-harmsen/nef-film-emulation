import { useEffect, useRef, useState, type MouseEvent } from "react";
import {api, type ImageEntry, type Job, type Listing, type LoupeMeta, type OutputOptions, type VideoInfo} from "../api";
import { Segmented } from "./Controls";

/* ---------- Histogram ---------------------------------------------------------- */

export function Histogram({ url }: { url: string | null }) {
  const [bins, setBins] = useState<number[][] | null>(null);
  useEffect(() => {
    if (!url) return;
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const c = document.createElement("canvas");
      const k = Math.min(1, 320 / Math.max(img.width, img.height));
      c.width = Math.max(1, Math.round(img.width * k));
      c.height = Math.max(1, Math.round(img.height * k));
      const ctx = c.getContext("2d")!;
      ctx.drawImage(img, 0, 0, c.width, c.height);
      const data = ctx.getImageData(0, 0, c.width, c.height).data;
      const h = [new Array(64).fill(0), new Array(64).fill(0), new Array(64).fill(0)];
      for (let i = 0; i < data.length; i += 4) for (let ch = 0; ch < 3; ch++) h[ch][data[i + ch] >> 2]++;
      setBins(h);
    };
    img.src = url;
    return () => {
      cancelled = true;
    };
  }, [url]);
  if (!bins) return <div className="histogram empty" />;
  const max = Math.max(...bins.flatMap((b) => b.slice(1, 63)), 1);
  const path = (b: number[]) =>
    "M0,60 " + b.map((v, i) => `L${(i / 63) * 200},${60 - Math.min(1, v / max) * 58}`).join(" ") + " L200,60 Z";
  return (
    <svg className="histogram" viewBox="0 0 200 60" preserveAspectRatio="none" aria-label="Histogram">
      <path d={path(bins[0])} fill="rgba(240,80,70,.55)" />
      <path d={path(bins[1])} fill="rgba(90,210,110,.5)" />
      <path d={path(bins[2])} fill="rgba(80,140,250,.55)" />
    </svg>
  );
}

/* ---------- Loupe ---------------------------------------------------------------- */

export function Loupe({
  url,
  meta,
  loading,
  zoom,
  onZoom,
  onClose,
}: {
  url: string | null;
  meta: LoupeMeta | null;
  loading: boolean;
  zoom: number;
  onZoom: (z: number) => void;
  onClose: () => void;
}) {
  return (
    <div className="loupe">
      <div className="loupe-head">
        <span>Grain loupe</span>
        <Segmented
          small
          value={String(zoom)}
          onChange={(v) => onZoom(Number(v))}
          options={[
            { value: "1", label: "100%" },
            { value: "2", label: "200%" },
            { value: "4", label: "400%" },
          ]}
        />
        <button className="ghost icon" onClick={onClose} title="Close (L)">
          ✕
        </button>
      </div>
      <div className="loupe-img">
        {url ? <img src={url} alt="True grain crop" className={loading ? "stale" : ""} /> : <div className="loupe-empty">Click the image to inspect true grain</div>}
        {loading && <div className="loupe-loading">developing…</div>}
      </div>
      {meta && (
        <div className="loupe-foot mono">
          {meta.size}×{meta.size}px at ({meta.x0}, {meta.y0}) · {meta.pixel_um} µm/px on film
        </div>
      )}
    </div>
  );
}

/* ---------- Film strip / light table ------------------------------------------- */

export function Strip({
  images,
  active,
  selected,
  layout,
  onClick,
  onOpen,
}: {
  images: ImageEntry[];
  active: string | null;
  selected: Set<string>;
  layout: "strip" | "table";
  onClick: (e: MouseEvent, path: string) => void;
  onOpen: (path: string) => void;
}) {
  const activeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    activeRef.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active]);
  return (
    <div className={layout === "strip" ? "strip" : "table"}>
      {images.map((im, i) => (
        <button
          key={im.path}
          ref={im.path === active ? activeRef : undefined}
          className={`frame${im.path === active ? " active" : ""}${selected.has(im.path) ? " selected" : ""}`}
          onClick={(e) => onClick(e, im.path)}
          onDoubleClick={() => onOpen(im.path)}
          title={im.name}
        >
          <img src={api.thumbUrl(im.path)} alt="" loading="lazy" draggable={false} />
          <span className="frame-no mono">{String(i + 1).padStart(2, "0")}</span>
          {im.video && <span className="frame-video">▶ {im.name.split(".").pop()}</span>}
          {im.stock && <span className="frame-stock">{im.stock.replace("cinestill", "CS ").replace("portra", "P")}</span>}
          {layout === "table" && <span className="frame-name">{im.name}</span>}
        </button>
      ))}
    </div>
  );
}

/* ---------- Video timeline -------------------------------------------------------- */

const clock = (x: number) => {
  const m = Math.floor(x / 60);
  return `${m}:${(x - m * 60).toFixed(2).padStart(5, "0")}`;
};

export function VideoBar({ info, fps, t, onChange }: { info: VideoInfo; fps: number; t: number; onChange: (t: number) => void }) {
  const frame = 1 / fps;
  const last = Math.max(0, info.duration - frame);
  const go = (x: number) => onChange(Math.min(last, Math.max(0, Math.round(x / frame) * frame)));
  return (
    <div className="videobar">
      <button className="ghost icon" onClick={() => go(t - frame)} title="Previous frame (,)">
        ‹
      </button>
      <input type="range" min={0} max={last} step={frame} value={t} onChange={(e) => go(Number(e.target.value))} title="Preview frame" />
      <button className="ghost icon" onClick={() => go(t + frame)} title="Next frame (.)">
        ›
      </button>
      <span className="mono small">
        {clock(t)} / {clock(info.duration)} · {fps < info.fps - 0.01 ? `${fps} fps (from ${info.fps.toFixed(2)})` : `${info.fps.toFixed(2)} fps`} · {info.width}×{info.height}
        {info.audio_codec ? " · ♪" : ""}
      </span>
    </div>
  );
}

/* ---------- Folder browser --------------------------------------------------------- */

export function Browser({ start, onPick, onClose }: { start: string | null; onPick: (l: Listing) => void; onClose: () => void }) {
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const go = (path?: string) =>
    api
      .browse(path)
      .then((l) => {
        setListing(l);
        setError(null);
      })
      .catch((e) => setError(String(e)));
  useEffect(() => {
    go(start ?? undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal browser" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>Open a folder</h2>
          <button className="ghost icon" onClick={onClose}>
            ✕
          </button>
        </div>
        {listing && (
          <>
            <div className="roots">
              {listing.roots.map((r) => (
                <button key={r.path} className="chip" onClick={() => go(r.path)}>
                  {r.name}
                </button>
              ))}
            </div>
            <div className="crumbs mono">{listing.path}</div>
            <div className="dirlist">
              {listing.parent && (
                <button className="dir" onClick={() => go(listing.parent!)}>
                  ↑ ..
                </button>
              )}
              {listing.dirs.map((d) => (
                <button key={d.path} className="dir" onClick={() => go(d.path)}>
                  ▸ {d.name}
                </button>
              ))}
              {listing.dirs.length === 0 && !listing.parent && <div className="muted">No subfolders</div>}
            </div>
            <div className="modal-foot">
              <span className="muted">
                {listing.images.length} image{listing.images.length === 1 ? "" : "s"} here
                {listing.images.filter((i) => i.raw).length ? ` · ${listing.images.filter((i) => i.raw).length} RAW` : ""}
              </span>
              <button className="primary" disabled={listing.images.length === 0} onClick={() => onPick(listing)}>
                Open this folder
              </button>
            </div>
          </>
        )}
        {error && <div className="error">{error}</div>}
      </div>
    </div>
  );
}

/* ---------- Queue ----------------------------------------------------------------- */

export function Queue({ jobs, onClose }: { jobs: Job[]; onClose: () => void }) {
  return (
    <div className="popover queue">
      <div className="modal-head">
        <h2>Develop queue</h2>
        <div>
          <button className="ghost" onClick={() => api.clearJobs()}>
            Clear finished
          </button>
          <button className="ghost icon" onClick={onClose}>
            ✕
          </button>
        </div>
      </div>
      {jobs.length === 0 && <div className="muted pad">Nothing developed yet.</div>}
      <div className="joblist">
        {[...jobs].reverse().map((j) => (
          <div key={j.id} className={`job ${j.state}`}>
            <div className="job-row">
              <span className="job-name">{j.name}</span>
              <span className="job-state">{j.state === "running" ? j.stage : j.state}</span>
            </div>
            <div className="progress">
              <div style={{ width: `${Math.round(j.progress * 100)}%` }} />
            </div>
            <div className="job-row small">
              {j.output ? (
                <a href={api.outputUrl(j.output)} target="_blank" rel="noreferrer" className="mono">
                  {j.output}
                </a>
              ) : (
                <span className="muted mono">{j.error ?? j.output_dir}</span>
              )}
              {(j.state === "queued" || j.state === "running") && (
                <button className="ghost" onClick={() => api.cancelJob(j.id)}>
                  Cancel
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ---------- Export dialog ---------------------------------------------------------- */

export function ExportDialog({
  count,
  videos,
  initial,
  folder,
  onGo,
  onClose,
}: {
  count: number;
  videos: number;
  initial: OutputOptions;
  folder: string | null;
  onGo: (o: OutputOptions) => void;
  onClose: () => void;
}) {
  const [o, setO] = useState<OutputOptions>({ ...initial, video: initial.video ?? { codec: "h264", grain: "fast" } });
  const vo = o.video!;
  const photos = count - videos;
  return (
    <div className="modal-back" onClick={onClose}>
      <div className="modal export" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <h2>
            Develop{" "}
            {[photos > 0 && `${photos} photo${photos === 1 ? "" : "s"}`, videos > 0 && `${videos} video${videos === 1 ? "" : "s"}`].filter(Boolean).join(" and ")}
          </h2>
          <button className="ghost icon" onClick={onClose}>
            ✕
          </button>
        </div>
        <div className="form">
          {videos > 0 && (
            <>
              <div className="form-head">
                {videos} video{videos > 1 ? "s" : ""} · full resolution, frame rate and audio kept
              </div>
              <label>
                <span>Video</span>
                <Segmented
                  value={vo.codec}
                  onChange={(v) => setO({ ...o, video: { ...vo, codec: v } })}
                  options={[
                    { value: "h264", label: "H.264 MP4", title: "High-bitrate H.264, plays everywhere" },
                    { value: "prores", label: "ProRes 422 HQ", title: "10-bit ProRes .mov, for further editing" },
                  ]}
                />
              </label>
              <label>
                <span>Grain</span>
                <Segmented
                  value={vo.grain}
                  onChange={(v) => setO({ ...o, video: { ...vo, grain: v } })}
                  options={[
                    { value: "fast", label: "Fast", title: "Statistically identical grain, fresh every frame (default)" },
                    { value: "true", label: "True", title: "Grain-level simulation: slower" },
                    { value: "off", label: "Off" },
                  ]}
                />
              </label>
              {photos > 0 && <div className="form-head">{photos} photo{photos > 1 ? "s" : ""}</div>}
            </>
          )}
          {photos > 0 && (<>
          <label>
            <span>Format</span>
            <Segmented
              value={o.type}
              onChange={(v) => setO({ ...o, type: v })}
              options={[
                { value: "jpg", label: "JPEG" },
                { value: "tiff", label: "TIFF 16-bit" },
                { value: "png", label: "PNG" },
              ]}
            />
          </label>
          {o.type === "jpg" && (
            <label>
              <span>Quality</span>
              <input type="number" min={60} max={100} value={o.quality} onChange={(e) => setO({ ...o, quality: Number(e.target.value) })} />
            </label>
          )}
          <label>
            <span>Size</span>
            <select value={o.long_edge ?? 0} onChange={(e) => setO({ ...o, long_edge: Number(e.target.value) || null })}>
              <option value={0}>Full resolution</option>
              <option value={4000}>4000 px long edge</option>
              <option value={2400}>2400 px long edge</option>
              <option value={1600}>1600 px long edge</option>
            </select>
          </label>
          </>)}
          <label>
            <span>Folder</span>
            <input
              type="text"
              placeholder={folder ? `${folder}\\developed` : "next to the source, in /developed"}
              value={o.dir ?? ""}
              onChange={(e) => setO({ ...o, dir: e.target.value || null })}
            />
          </label>
        </div>
        <div className="modal-foot">
          <span className="muted">Settings are saved next to each source file.</span>
          <button className="primary" onClick={() => onGo(o)}>
            Develop
          </button>
        </div>
      </div>
    </div>
  );
}

/* ---------- Development animation ------------------------------------------------- */

const STAGE_WORDS: Record<string, string> = {
  queued: "Waiting for the tank…",
  loading: "Loading the reel…",
  metering: "Developer at 38 °C…",
  developing: "Developing…",
  saving: "Fix · wash · scan…",
  done: "Dry.",
};

export function DevelopOverlay({ negative, positive, job, aspect }: { negative: string | null; positive: string | null; job: Job; aspect: number }) {
  const p = job.progress;
  const size = aspect >= 1 ? { width: "min(70%, 900px)" } : { height: "68%" };
  return (
    <div className="develop-overlay">
      <div className="tray" style={{ aspectRatio: String(aspect), ...size }}>
        {negative && <img src={negative} alt="" className="neg" style={{ opacity: 1 - Math.min(1, p * 1.2) }} />}
        {positive && <img src={positive} alt="" className="pos" style={{ opacity: Math.min(1, Math.max(0, (p - 0.3) / 0.6)) }} />}
        <div className="safelight" />
      </div>
      <div className="develop-caption">
        <span>{STAGE_WORDS[job.state === "running" ? job.stage : job.state] ?? job.stage}</span>
        <div className="progress">
          <div style={{ width: `${Math.round(p * 100)}%` }} />
        </div>
      </div>
    </div>
  );
}
