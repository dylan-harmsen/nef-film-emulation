import { useRef, type ReactNode } from "react";

interface SliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  /** Map slider position <-> value, e.g. logarithmic for Kelvin. */
  scale?: "linear" | "log";
  hint?: string;
  disabled?: boolean;
  marks?: number[];
}

/** Labelled slider. Double-click resets to default; hold Shift for fine steps. */
export function Slider(p: SliderProps) {
  const fine = useRef(false);
  const toPos = (v: number) => (p.scale === "log" ? Math.log(v) : v);
  const fromPos = (x: number) => (p.scale === "log" ? Math.exp(x) : x);
  const lo = toPos(p.min);
  const hi = toPos(p.max);
  const pos = toPos(p.value);
  const pct = ((pos - lo) / (hi - lo)) * 100;
  const zeroPct = p.scale !== "log" && p.min < 0 && p.max > 0 ? ((0 - lo) / (hi - lo)) * 100 : null;
  const changed = Math.abs(p.value - p.defaultValue) > 1e-9;
  const fmt = p.format ?? ((v: number) => v.toFixed(2));

  const snap = (v: number) => {
    const step = fine.current ? p.step / 5 : p.step;
    return p.scale === "log" ? v : Math.round(v / step) * step;
  };

  return (
    <div className={`slider${p.disabled ? " disabled" : ""}`} title={p.hint}>
      <div className="slider-head">
        <span className="slider-label">{p.label}</span>
        <button
          className={`slider-value${changed ? " changed" : ""}`}
          onClick={() => p.onChange(p.defaultValue)}
          title="Reset"
          disabled={p.disabled}
        >
          {fmt(p.value)}
        </button>
      </div>
      <div className="slider-track-wrap">
        <div className="slider-track">
          {zeroPct !== null ? (
            <div
              className="slider-fill"
              style={{ left: `${Math.min(zeroPct, pct)}%`, width: `${Math.abs(pct - zeroPct)}%` }}
            />
          ) : (
            <div className="slider-fill" style={{ left: 0, width: `${pct}%` }} />
          )}
          {p.marks?.map((m) => (
            <div key={m} className="slider-mark" style={{ left: `${((toPos(m) - lo) / (hi - lo)) * 100}%` }} />
          ))}
        </div>
        <input
          type="range"
          min={lo}
          max={hi}
          step={p.scale === "log" ? (hi - lo) / 400 : p.step / 5}
          value={pos}
          disabled={p.disabled}
          onKeyDown={(e) => (fine.current = e.shiftKey)}
          onPointerDown={(e) => (fine.current = e.shiftKey)}
          onDoubleClick={() => p.onChange(p.defaultValue)}
          onChange={(e) => p.onChange(snap(fromPos(Number(e.target.value))))}
        />
      </div>
    </div>
  );
}

interface SegmentedProps<T extends string> {
  value: T;
  options: { value: T; label: ReactNode; title?: string; disabled?: boolean }[];
  onChange: (v: T) => void;
  small?: boolean;
}

export function Segmented<T extends string>({ value, options, onChange, small }: SegmentedProps<T>) {
  return (
    <div className={`segmented${small ? " small" : ""}`} role="radiogroup">
      {options.map((o) => (
        <button
          key={o.value}
          role="radio"
          aria-checked={o.value === value}
          className={o.value === value ? "on" : ""}
          title={o.title}
          disabled={o.disabled}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ label, checked, onChange, hint }: { label: string; checked: boolean; onChange: (v: boolean) => void; hint?: string }) {
  return (
    <label className="toggle" title={hint}>
      <span>{label}</span>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="toggle-ui" aria-hidden />
    </label>
  );
}

export function Section({ title, aside, children, defaultOpen = true }: { title: string; aside?: ReactNode; children: ReactNode; defaultOpen?: boolean }) {
  return (
    <details className="section" open={defaultOpen}>
      <summary>
        <span className="section-title">{title}</span>
        {aside && <span className="section-aside">{aside}</span>}
      </summary>
      <div className="section-body">{children}</div>
    </details>
  );
}
