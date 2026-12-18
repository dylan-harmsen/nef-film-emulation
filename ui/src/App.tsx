import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { api, type Info, type Job, type Listing, type LoupeMeta, type OutputOptions, type PreviewMeta, type Settings, type VideoInfo, type View } from "./api";
import { Browser, DevelopOverlay, ExportDialog, Histogram, Loupe, Queue, Strip, VideoBar } from "./components/Bits";
import { Segmented } from "./components/Controls";
import { Panels, type FieldKey } from "./components/Panels";
import { Viewer, type ViewMode } from "./components/Viewer";

type Preview = { url: string; meta: PreviewMeta };
const LOUPE_SIZE = 420;

function setField(s: Settings, key: FieldKey, value: unknown): Settings {
  if (key.startsWith("scan.")) {
    const k = key.slice(5) as keyof Settings["scan"];
    return { ...s, scan: { ...s.scan, [k]: value } };
  }
  return { ...s, [key]: value } as Settings;
}

const isTyping = (t: EventTarget | null) =>
  t instanceof HTMLElement && (t.tagName === "SELECT" || t.tagName === "TEXTAREA" || (t.tagName === "INPUT" && (t as HTMLInputElement).type !== "range" && (t as HTMLInputElement).type !== "checkbox"));

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [folder, setFolder] = useState<Listing | null>(null);
  const [browserOpen, setBrowserOpen] = useState(false);
  const [active, setActive] = useState<string | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [settings, setSettings] = useState<Record<string, Settings>>({});
  const [layout, setLayout] = useState<"strip" | "table">("strip");
  const [mode, setMode] = useState<ViewMode>("positive");
  const [showBefore, setShowBefore] = useState(false);
  const [pos, setPos] = useState<Preview | null>(null);
  const [neg, setNeg] = useState<Preview | null>(null);
  const [digital, setDigital] = useState<Preview | null>(null);
  const [busy, setBusy] = useState(false);
  const [loupeOn, setLoupeOn] = useState(false);
  const [loupe, setLoupe] = useState<{ cx: number; cy: number; zoom: number; url: string | null; meta: LoupeMeta | null; loading: boolean }>({
    cx: 0.5,
    cy: 0.5,
    zoom: 1,
    url: null,
    meta: null,
    loading: false,
  });
  const [jobs, setJobs] = useState<Job[]>([]);
  const [queueOpen, setQueueOpen] = useState(false);
  const [exportFor, setExportFor] = useState<string[] | null>(null);
  const [output, setOutput] = useState<OutputOptions>(() => {
    try {
      return JSON.parse(localStorage.getItem("filmsim.output") ?? "") as OutputOptions;
    } catch {
      return { dir: null, type: "jpg", quality: 95, long_edge: null };
    }
  });
  const [watchJob, setWatchJob] = useState<number | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [videoInfo, setVideoInfo] = useState<Record<string, VideoInfo>>({});
  const [frameTime, setFrameTime] = useState<Record<string, number>>({});
  const clipboard = useRef<Settings | null>(null);
  const seq = useRef<Record<string, number>>({});
  const saveTimers = useRef<Record<string, number>>({});
  const digitalFor = useRef<string | null>(null);

  const flash = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((t) => (t === msg ? null : t)), 1800);
  };

  /* ---------- boot ---------- */
  useEffect(() => {
    api
      .info()
      .then(setInfo)
      .catch((e) => setError(String(e)));
    const last = localStorage.getItem("filmsim.folder");
    if (last) api.browse(last).then((l) => (l.images.length ? openFolder(l) : setBrowserOpen(true)), () => setBrowserOpen(true));
    else setBrowserOpen(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const openFolder = (l: Listing) => {
    setFolder(l);
    setBrowserOpen(false);
    localStorage.setItem("filmsim.folder", l.path);
    const first = l.images[0]?.path ?? null;
    setActive(first);
    setSelected(new Set(first ? [first] : []));
  };

  const refreshFolder = useCallback(() => {
    if (folder) api.browse(folder.path).then((l) => setFolder((f) => (f && f.path === l.path ? { ...f, images: l.images } : f)));
  }, [folder]);

  /* ---------- per-frame settings ---------- */
  const ensureLoaded = useCallback(
    async (paths: string[]) => {
      const missing = paths.filter((p) => !settings[p]);
      if (!missing.length) return;
      const loaded = await Promise.all(missing.map((p) => api.getSettings(p).then((r) => [p, r.settings] as const)));
      setSettings((prev) => {
        const next = { ...prev };
        for (const [p, s] of loaded) if (!next[p]) next[p] = s;
        return next;
      });
    },
    [settings],
  );

  useEffect(() => {
    ensureLoaded([...(active ? [active] : []), ...selected]);
  }, [active, selected, ensureLoaded]);

  const scheduleSave = (path: string, s: Settings) => {
    window.clearTimeout(saveTimers.current[path]);
    saveTimers.current[path] = window.setTimeout(() => {
      api.saveSettings(path, s).then(() => {
        setFolder((f) => (f ? { ...f, images: f.images.map((i) => (i.path === path ? { ...i, stock: s.stock } : i)) } : f));
      });
    }, 700);
  };

  const editTargets = useMemo(() => {
    if (!active) return [];
    return selected.size > 1 && selected.has(active) ? [...selected] : [active];
  }, [active, selected]);

  const set = (key: FieldKey, value: unknown) => {
    setSettings((prev) => {
      const next = { ...prev };
      for (const p of editTargets) {
        if (!next[p]) continue;
        next[p] = setField(next[p], key, value);
        scheduleSave(p, next[p]);
      }
      return next;
    });
  };

  const current = active ? settings[active] : undefined;

  /* ---------- video ---------- */
  const images = folder?.images ?? [];
  const activeIsVideo = !!images.find((i) => i.path === active)?.video;
  useEffect(() => {
    if (!active || !activeIsVideo || videoInfo[active]) return;
    api
      .videoInfo(active)
      .then((vi) => setVideoInfo((m) => ({ ...m, [active]: vi })))
      .catch((e) => flash(String(e)));
  }, [active, activeIsVideo, videoInfo]);
  const vinfo = active && activeIsVideo ? videoInfo[active] : undefined;
  const t = active && vinfo ? (frameTime[active] ?? vinfo.default_time) : undefined;
  // The developed clip's frame rate: the chosen camera rate when it's below the source's.
  const outFps = vinfo ? (current && current.video_fps > 0 && current.video_fps < vinfo.fps - 0.01 ? current.video_fps : vinfo.fps) : 0;
  const setT = (x: number) => active && setFrameTime((m) => ({ ...m, [active]: x }));

  /* ---------- previews ---------- */
  const requestPreview = useCallback(
    (view: View, path: string, s: Settings, apply: (p: Preview) => void, time?: number) => {
      const n = (seq.current[view] = (seq.current[view] ?? 0) + 1);
      return api.preview(path, s, view, n, time).then((r) => {
        if (r && n === seq.current[view]) apply(r);
        return r;
      });
    },
    [],
  );

  useEffect(() => {
    if (!active || !current) return;
    setBusy(true);
    const timer = window.setTimeout(() => {
      const wants: Promise<unknown>[] = [requestPreview("positive", active, current, setPos, t)];
      if (mode === "negative") wants.push(requestPreview("negative", active, current, setNeg, t));
      Promise.allSettled(wants).then((rs) => {
        setBusy(false);
        const failed = rs.find((r): r is PromiseRejectedResult => r.status === "rejected");
        if (failed) flash(`Preview failed: ${failed.reason}`);
      });
    }, 60);
    return () => window.clearTimeout(timer);
  }, [active, current, mode, requestPreview, t]);

  // Digital original only depends on the file (and the frame of a video).
  useEffect(() => {
    if (!active || !current || (mode !== "split" && !showBefore)) return;
    const key = `${active}@${t ?? ""}`;
    if (digitalFor.current === key) return;
    digitalFor.current = key;
    requestPreview("digital", active, current, setDigital, t);
  }, [active, current, mode, showBefore, requestPreview, t]);

  useEffect(() => {
    setNeg(null);
    setDigital(null);
    digitalFor.current = null;
    setLoupe((l) => ({ ...l, url: null, meta: null }));
  }, [active]);

  /* ---------- loupe ---------- */
  const loupeSeq = useRef(0);
  const runLoupe = useCallback(
    (cx: number, cy: number, zoom: number) => {
      if (!active || !current) return;
      const n = ++loupeSeq.current;
      setLoupe((l) => ({ ...l, cx, cy, zoom, loading: true }));
      api
        .loupe(active, current, cx, cy, LOUPE_SIZE, zoom, t)
        .then((r) => n === loupeSeq.current && setLoupe({ cx, cy, zoom, url: r.url, meta: r.meta, loading: false }))
        .catch((e) => {
          setLoupe((l) => ({ ...l, loading: false }));
          flash(String(e));
        });
    },
    [active, current, t],
  );
  // Re-develop the loupe crop when settings (or the video frame) change.
  useEffect(() => {
    if (!loupeOn || !loupe.url) return;
    const timer = window.setTimeout(() => runLoupe(loupe.cx, loupe.cy, loupe.zoom), 350);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current, t]);

  /* ---------- jobs ---------- */
  const hasRunning = jobs.some((j) => j.state === "queued" || j.state === "running");
  const prevJobs = useRef<Job[]>([]);
  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const r = await api.jobs();
        if (!alive) return;
        const finished = r.jobs.some((j) => j.state === "done" && prevJobs.current.some((p) => p.id === j.id && p.state !== "done"));
        prevJobs.current = r.jobs;
        setJobs(r.jobs);
        if (finished) refreshFolder();
      } catch {
        /* server restarting */
      }
    };
    tick();
    const id = window.setInterval(tick, hasRunning ? 400 : 2500);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, [hasRunning, refreshFolder]);

  const watched = jobs.find((j) => j.id === watchJob) ?? null;
  useEffect(() => {
    if (watched && watched.state !== "queued" && watched.state !== "running") {
      const t = window.setTimeout(() => setWatchJob(null), 1400);
      if (watched.state === "done") flash(`Developed → ${watched.output}`);
      if (watched.state === "error") flash(`Failed: ${watched.error}`);
      return () => window.clearTimeout(t);
    }
  }, [watched]);

  const startDevelop = (paths: string[], o: OutputOptions) => {
    localStorage.setItem("filmsim.output", JSON.stringify(o));
    setOutput(o);
    setExportFor(null);
    const items = paths.filter((p) => settings[p]).map((p) => ({ path: p, settings: settings[p] }));
    if (active && current && !neg) requestPreview("negative", active, current, setNeg);
    api.render(items, o).then((r) => {
      setJobs((j) => [...j, ...r.jobs]);
      const mine = r.jobs.find((j) => j.path === active) ?? r.jobs[0];
      if (mine) setWatchJob(mine.id);
    });
  };

  /* ---------- selection ---------- */
  const onFrameClick = (e: MouseEvent, path: string) => {
    if (e.shiftKey && active) {
      const a = images.findIndex((i) => i.path === active);
      const b = images.findIndex((i) => i.path === path);
      const [lo, hi] = a < b ? [a, b] : [b, a];
      setSelected(new Set(images.slice(lo, hi + 1).map((i) => i.path)));
      setActive(path);
    } else if (e.ctrlKey || e.metaKey) {
      const next = new Set(selected);
      if (next.has(path) && next.size > 1) next.delete(path);
      else next.add(path);
      setSelected(next);
      setActive(path);
    } else {
      setSelected(new Set([path]));
      setActive(path);
    }
  };

  const step = (d: number) => {
    if (!images.length) return;
    const i = Math.max(0, images.findIndex((x) => x.path === active));
    const next = images[Math.min(images.length - 1, Math.max(0, i + d))].path;
    setActive(next);
    setSelected(new Set([next]));
  };

  /* ---------- keyboard ---------- */
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (isTyping(e.target) || exportFor || browserOpen) return;
      const onRange = e.target instanceof HTMLInputElement && e.target.type === "range";
      if (e.code === "Space") {
        e.preventDefault();
        setShowBefore(true);
      } else if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && !onRange) {
        e.preventDefault();
        step(e.key === "ArrowRight" ? 1 : -1);
      } else if ((e.ctrlKey || e.metaKey) && e.key === "c" && current) {
        clipboard.current = current;
        flash("Settings copied");
      } else if ((e.ctrlKey || e.metaKey) && e.key === "v" && clipboard.current) {
        const src = clipboard.current;
        setSettings((prev) => {
          const next = { ...prev };
          for (const p of selected.size ? [...selected] : active ? [active] : []) {
            next[p] = { ...src, seed: prev[p]?.seed ?? src.seed };
            scheduleSave(p, next[p]);
          }
          return next;
        });
        flash(`Settings pasted to ${Math.max(1, selected.size)} frame${selected.size > 1 ? "s" : ""}`);
      } else if ((e.ctrlKey || e.metaKey) && e.key === "a") {
        e.preventDefault();
        setSelected(new Set(images.map((i) => i.path)));
      } else if (e.key === "n" || e.key === "N") setMode((m) => (m === "negative" ? "positive" : "negative"));
      else if (e.key === "b" || e.key === "B") setMode((m) => (m === "split" ? "positive" : "split"));
      else if (e.key === "l" || e.key === "L") setLoupeOn((v) => !v);
      else if (e.key === "g" || e.key === "G") setLayout((v) => (v === "strip" ? "table" : "strip"));
      else if ((e.key === "," || e.key === ".") && vinfo && t !== undefined)
        setT(Math.min(Math.max(0, vinfo.duration - 1 / outFps), Math.max(0, Math.floor(t * outFps + 0.05) / outFps + (e.key === "." ? 1 : -1) / outFps)));
      else if ((e.key === "d" || e.key === "D") && active) setExportFor(editTargets);
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") setShowBefore(false);
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  });

  /* ---------- render ---------- */
  if (error) return <div className="fatal">Could not reach the filmsim engine: {error}</div>;
  if (!info) return <div className="fatal">Warming up the darkroom…</div>;

  const activeEntry = images.find((i) => i.path === active);
  const meta = pos?.meta;
  const stockName = current ? info.stocks.find((s) => s.id === current.stock)?.name : "";

  return (
    <div className={`app layout-${layout}`}>
      <header>
        <div className="brand">
          <span className="brand-mark" />
          filmsim
        </div>
        <button className="folder-btn" onClick={() => setBrowserOpen(true)} title="Open folder">
          <span className="muted">Folder</span> <span className="mono">{folder ? folder.path : "—"}</span>
        </button>
        <Segmented
          small
          value={layout}
          onChange={setLayout}
          options={[
            { value: "strip", label: "Darkroom", title: "Edit (G)" },
            { value: "table", label: "Light table", title: "Grid of all frames (G)" },
          ]}
        />
        <div className="spacer" />
        <span className="device mono" title="Compute device">
          {info.device === "cuda" ? info.device_name : "CPU"}
        </span>
        <button className="ghost" onClick={() => setQueueOpen((v) => !v)}>
          Queue{jobs.some((j) => j.state === "running" || j.state === "queued") ? ` · ${jobs.filter((j) => j.state === "running" || j.state === "queued").length}` : ""}
        </button>
        <button className="primary" disabled={!active} onClick={() => setExportFor(editTargets)} title="Render full resolution with true grain (D)">
          Develop{editTargets.length > 1 ? ` ${editTargets.length}` : ""}
        </button>
      </header>

      {layout === "table" ? (
        <main className="table-main">
          <Strip images={images} active={active} selected={selected} layout="table" onClick={onFrameClick} onOpen={(p) => (setActive(p), setLayout("strip"))} />
        </main>
      ) : (
        <main>
          <section className="center">
            <div className="viewer-bar">
              <Segmented
                small
                value={mode}
                onChange={setMode}
                options={[
                  { value: "positive", label: "Positive" },
                  { value: "negative", label: "Negative", title: "N" },
                  { value: "split", label: "Before / after", title: "B — or hold Space" },
                ]}
              />
              <button className={`ghost${loupeOn ? " on" : ""}`} onClick={() => setLoupeOn((v) => !v)} title="Grain loupe (L)">
                Loupe
              </button>
              <div className="spacer" />
              {activeEntry && (
                <span className="frame-info mono">
                  {activeEntry.name}
                  {meta ? ` · ${meta.full_width}×${meta.full_height}` : ""} · {stockName}
                  {meta?.timings ? ` · ${Object.values(meta.timings).reduce((a, b) => a + b, 0)} ms` : ""}
                </span>
              )}
            </div>
            <Viewer
              positive={pos?.url ?? null}
              negative={neg?.url ?? null}
              digital={digital?.url ?? null}
              width={meta?.width ?? 0}
              height={meta?.height ?? 0}
              mode={mode}
              showBefore={showBefore}
              loupeTool={loupeOn}
              loupeAt={loupeOn && loupe.meta && meta ? { cx: loupe.cx, cy: loupe.cy, frac: loupe.meta.size / meta.full_width } : null}
              busy={busy}
              onPickLoupe={(cx, cy) => runLoupe(cx, cy, loupe.zoom)}
            />
            {vinfo && t !== undefined && <VideoBar info={vinfo} fps={outFps} t={t} onChange={setT} />}
            {meta?.notes?.length ? <div className="notice">{meta.notes.join(" ")}</div> : null}
            {loupeOn && <Loupe url={loupe.url} meta={loupe.meta} loading={loupe.loading} zoom={loupe.zoom} onZoom={(z) => runLoupe(loupe.cx, loupe.cy, z)} onClose={() => setLoupeOn(false)} />}
            {watched && (watched.path === active || editTargets.length > 1) && <DevelopOverlay negative={neg?.url ?? null} positive={pos?.url ?? null} job={watched} aspect={meta ? meta.width / meta.height : 1.5} />}
          </section>
          <aside>
            <Histogram url={pos?.url ?? null} />
            {current ? (
              <Panels info={info} s={current} editingCount={editTargets.length} set={set} isVideo={activeIsVideo} onReroll={() => set("seed", Math.floor(Math.random() * 1e6))} />
            ) : (
              <div className="muted pad">No frame selected.</div>
            )}
            {active && (
              <div className="aside-foot">
                <button
                  className="ghost"
                  onClick={() => {
                    for (const p of editTargets) api.resetSettings(p);
                    setSettings((prev) => {
                      const next = { ...prev };
                      for (const p of editTargets) next[p] = info.defaults;
                      return next;
                    });
                    refreshFolder();
                  }}
                >
                  Reset to defaults
                </button>
                <span className="muted small">Ctrl+C / Ctrl+V copy settings</span>
              </div>
            )}
          </aside>
          <footer>
            <Strip images={images} active={active} selected={selected} layout="strip" onClick={onFrameClick} onOpen={setActive} />
          </footer>
        </main>
      )}

      {queueOpen && <Queue jobs={jobs} onClose={() => setQueueOpen(false)} />}
      {browserOpen && <Browser start={folder?.path ?? null} onPick={openFolder} onClose={() => folder && setBrowserOpen(false)} />}
      {exportFor && <ExportDialog count={exportFor.length} videos={exportFor.filter((p) => images.find((i) => i.path === p)?.video).length} initial={output} folder={folder?.path ?? null} onGo={(o) => startDevelop(exportFor, o)} onClose={() => setExportFor(null)} />}
      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
