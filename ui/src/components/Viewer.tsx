import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

export type ViewMode = "positive" | "negative" | "split";

interface Props {
  positive: string | null;
  negative: string | null;
  digital: string | null;
  width: number;
  height: number;
  mode: ViewMode;
  showBefore: boolean; // space held
  loupeTool: boolean;
  loupeAt: { cx: number; cy: number; frac: number } | null;
  busy: boolean;
  onPickLoupe: (cx: number, cy: number) => void;
}

export function Viewer(p: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [cw, setCw] = useState(0);
  const [ch, setCh] = useState(0);
  const [zoom, setZoom] = useState(1); // relative to fit
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [split, setSplit] = useState(0.5);
  const drag = useRef<{ kind: "pan" | "split"; x: number; y: number; px: number; py: number; moved: boolean } | null>(null);

  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setCw(el.clientWidth);
      setCh(el.clientHeight);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // New frame size -> back to fit.
  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [p.width, p.height]);

  const fit = p.width && p.height && cw && ch ? Math.min((cw - 48) / p.width, (ch - 48) / p.height) : 1;
  const scale = fit * zoom;
  const w = p.width * scale;
  const h = p.height * scale;
  const left = (cw - w) / 2 + pan.x;
  const top = (ch - h) / 2 + pan.y;

  const onWheel = useCallback(
    (e: React.WheelEvent) => {
      const rect = box.current!.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const nz = Math.min(8, Math.max(1, zoom * Math.exp(-e.deltaY * 0.0015)));
      const k = nz / zoom;
      // keep the point under the cursor fixed
      const cx = (cw - p.width * fit * zoom) / 2 + pan.x;
      const cy = (ch - p.height * fit * zoom) / 2 + pan.y;
      const ncx = mx - (mx - cx) * k;
      const ncy = my - (my - cy) * k;
      setZoom(nz);
      setPan(nz === 1 ? { x: 0, y: 0 } : { x: ncx - (cw - p.width * fit * nz) / 2, y: ncy - (ch - p.height * fit * nz) / 2 });
    },
    [zoom, pan, cw, ch, fit, p.width, p.height],
  );

  const onPointerDown = (e: React.PointerEvent, kind: "pan" | "split") => {
    if (e.button !== 0) return;
    e.stopPropagation();
    (e.target as Element).setPointerCapture(e.pointerId);
    drag.current = { kind, x: e.clientX, y: e.clientY, px: pan.x, py: pan.y, moved: false };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.x;
    const dy = e.clientY - d.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
    if (d.kind === "pan" && zoom > 1) setPan({ x: d.px + dx, y: d.py + dy });
    if (d.kind === "split") {
      const rect = box.current!.getBoundingClientRect();
      setSplit(Math.min(1, Math.max(0, (e.clientX - rect.left - left) / w)));
    }
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current;
    drag.current = null;
    if (d && d.kind === "pan" && !d.moved && p.loupeTool) {
      const rect = box.current!.getBoundingClientRect();
      const cx = (e.clientX - rect.left - left) / w;
      const cy = (e.clientY - rect.top - top) / h;
      if (cx >= 0 && cx <= 1 && cy >= 0 && cy <= 1) p.onPickLoupe(cx, cy);
    }
  };

  const main = p.mode === "negative" ? p.negative : p.positive;
  const showDigitalFull = p.showBefore && p.digital;
  const splitOn = p.mode === "split" && p.digital && !showDigitalFull;

  return (
    <div
      ref={box}
      className={`viewer${p.loupeTool ? " loupe-tool" : ""}${zoom > 1 ? " zoomed" : ""}`}
      onWheel={onWheel}
      onPointerDown={(e) => onPointerDown(e, "pan")}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onDoubleClick={() => {
        setZoom(1);
        setPan({ x: 0, y: 0 });
      }}
    >
      {main ? (
        <div className="stage" style={{ left, top, width: w, height: h }}>
          <img src={showDigitalFull ? p.digital! : main} alt="" draggable={false} />
          {splitOn && (
            <>
              <img src={p.digital!} alt="" draggable={false} className="before" style={{ clipPath: `inset(0 ${(1 - split) * 100}% 0 0)` }} />
              <div className="split-handle" style={{ left: `${split * 100}%` }} onPointerDown={(e) => onPointerDown(e, "split")}>
                <span className="split-tag l">Digital</span>
                <span className="split-tag r">Film</span>
              </div>
            </>
          )}
          {p.loupeAt && (
            <div
              className="loupe-marker"
              style={{
                left: `${(p.loupeAt.cx - p.loupeAt.frac / 2) * 100}%`,
                top: `${(p.loupeAt.cy - (p.loupeAt.frac * p.width) / p.height / 2) * 100}%`,
                width: `${p.loupeAt.frac * 100}%`,
                height: `${((p.loupeAt.frac * p.width) / p.height) * 100}%`,
              }}
            />
          )}
          {showDigitalFull && <div className="badge before-badge">Digital original</div>}
        </div>
      ) : (
        <div className="viewer-empty">{p.busy ? "Loading…" : "Pick a frame"}</div>
      )}
      {p.busy && main && <div className="busy-dot" title="Rendering" />}
      {zoom > 1 && <div className="zoom-badge">{Math.round(zoom * 100)}% of fit · double-click to reset</div>}
    </div>
  );
}
