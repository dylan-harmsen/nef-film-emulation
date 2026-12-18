import type { Info, ScanParams, Settings, StockInfo } from "../api";
import { Section, Segmented, Slider, Toggle } from "./Controls";

const FORMAT_LABELS: Record<string, string> = {
  super8: "Super 8 · 5.8 × 4 mm",
  "16mm": "16mm cine · 10 × 7.5 mm",
  "110": "110 · 17 × 13 mm",
  half: "Half frame · 24 × 18 mm",
  "35mm": "35mm · 36 × 24 mm",
  "645": "6×4.5 · 56 × 42 mm",
  "6x6": "6×6 · 56 × 56 mm",
  "6x7": "6×7 · 70 × 56 mm",
};

const HALATION_INFO: Record<string, string> = {
  stock: "Stock: the film's own halo (red on Cinestill; faint red-orange on stocks with an anti-halation layer).",
  red: "Red: reflected light only reaches the bottom, red-sensitive layer.",
  orange: "Orange: also reaches the green layer a little.",
  yellow: "Yellow: reaches the red and green layers equally.",
  white: "White: re-exposes every layer — a neutral glow.",
  pink: "Pink: creative — red and blue layers.",
  green: "Green: creative — green layer only.",
  blue: "Blue: creative — mostly the blue layer.",
  custom: "Custom: set how strongly each layer is re-exposed.",
};

export type FieldKey = Exclude<keyof Settings, "scan"> | `scan.${keyof ScanParams}`;

interface Props {
  info: Info;
  s: Settings;
  editingCount: number;
  set: (key: FieldKey, value: unknown) => void;
  onReroll: () => void;
  isVideo?: boolean;
}

const STOCK_LOOK: Record<string, { band: string; text: string; tag: string }> = {
  portra400: { band: "linear-gradient(90deg,#f2b33d,#e8742c)", text: "#2a1a08", tag: "Colour negative · daylight" },
  cinestill800t: { band: "linear-gradient(90deg,#c8312b,#7d1a1a)", text: "#fff2ea", tag: "Colour negative · tungsten" },
  gold200: { band: "linear-gradient(90deg,#f6c945,#e7a52c)", text: "#2a1a08", tag: "Colour negative · daylight" },
  hp5: { band: "linear-gradient(90deg,#3c3c3c,#191919)", text: "#f2f2f2", tag: "Black & white" },
};

const DEV: Record<string, { label: string; times: Record<string, string> }> = {
  color_negative: {
    label: "C-41 developer · 38 °C",
    times: { "-2": "2:00", "-1": "2:30", "0": "3:15", "1": "4:15", "2": "5:30", "3": "7:00" },
  },
  bw_negative: {
    label: "Ilford ID-11 stock · 20 °C",
    times: { "-2": "≈5:00", "-1": "≈6:00", "0": "7:30", "1": "≈10:00", "2": "≈13:00", "3": "≈17:00" },
  },
};

const FILTER_LABELS: Record<string, string> = {
  none: "None",
  "85B": "85B — daylight → tungsten film",
  "80A": "80A — tungsten → daylight film",
  yellow: "Yellow (K2) — a little darker sky",
  orange: "Orange — dramatic sky",
  red: "Red (25) — near-black sky, smooth skin",
  green: "Green (X1) — lighter foliage",
};

const SCANNER_INFO: Record<string, { label: string; title: string }> = {
  neutral: { label: "Neutral", title: "A plain, accurate scan" },
  frontier: { label: "Frontier", title: "Fuji Frontier-ish: punchy, cool cyan-green skies and foliage" },
  noritsu: { label: "Noritsu", title: "Noritsu-ish: neutral-warm, softer contrast and highlights" },
};

const stops = (v: number) => {
  if (Math.abs(v) < 1e-6) return "0";
  const sign = v > 0 ? "+" : "−";
  const a = Math.abs(v);
  const whole = Math.floor(a + 1e-6);
  const frac = a - whole;
  const third = Math.round(frac * 3);
  const fracStr = third === 1 ? "⅓" : third === 2 ? "⅔" : "";
  return `${sign}${whole || !fracStr ? whole : ""}${fracStr}`;
};

function StockCard({ st, active, onPick }: { st: StockInfo; active: boolean; onPick: () => void }) {
  const look = STOCK_LOOK[st.id] ?? { band: "linear-gradient(90deg,#777,#444)", text: "#fff", tag: st.kind };
  return (
    <button className={`stock-card${active ? " active" : ""}`} onClick={onPick} title={st.notes}>
      <div className="stock-band" style={{ background: look.band, color: look.text }}>
        <span className="stock-iso">{st.box_speed}</span>
        <span className="stock-balance">{st.kind === "bw_negative" ? "BW" : st.balance_kelvin <= 3500 ? "T" : "D"}</span>
      </div>
      <div className="stock-name">{st.name}</div>
      <div className="stock-tag">{look.tag}</div>
    </button>
  );
}

export function Panels({ info, s, editingCount, set, onReroll, isVideo = false }: Props) {
  const d = info.defaults;
  const stock = info.stocks.find((x) => x.id === s.stock) ?? info.stocks[0];
  const box = stock.box_speed;
  const ei = s.ei ?? box;
  const eiStops = Math.log2(ei / box);
  const eiOptions = [-2, -1, 0, 1, 2, 3].map((k) => box * 2 ** k);
  const suggestPush = Math.round(eiStops);
  const bw = stock.kind === "bw_negative";
  const filters = info.filters[stock.kind] ?? ["none"];
  const dev = DEV[stock.kind] ?? DEV.color_negative;
  const pickStock = (st: StockInfo) => {
    set("stock", st.id);
    if (!(info.filters[st.kind] ?? []).includes(s.lens_filter)) set("lens_filter", "none");
  };

  return (
    <div className="panels">
      {editingCount > 1 && (
        <div className="editing-many">
          Editing <b>{editingCount}</b> frames — each change applies to all selected
        </div>
      )}

      <Section title="Film" aside={(FORMAT_LABELS[s.film_format] ?? s.film_format).split(" · ")[0]}>
        <div className="stock-grid">
          {info.stocks.map((st) => (
            <StockCard key={st.id} st={st} active={st.id === s.stock} onPick={() => pickStock(st)} />
          ))}
        </div>
        <div className="row">
          <span className="row-label">Format</span>
          <select value={s.film_format} onChange={(e) => set("film_format", e.target.value)} title="Frame size on the film: smaller frames show bigger grain and halation">
            {info.formats.map((f) => (
              <option key={f} value={f}>
                {FORMAT_LABELS[f] ?? f}
              </option>
            ))}
          </select>
        </div>
        <div className="row">
          <span className="row-label">Engine</span>
          <Segmented
            small
            value={s.engine ?? "physical"}
            onChange={(v) => set("engine", v as Settings["engine"])}
            options={[
              { value: "physical", label: "Physical", title: "Mode B: fitted layer matrices, curves, grain, halation" },
              { value: "spectral", label: "Spectral", title: "Mode C: per-pixel spectra through the film's sensitivities and dyes" },
            ]}
          />
        </div>
        {s.engine === "spectral" && (
          <p className="note">
            Spectral traces each colour as a light spectrum through the film's layers and dyes. The camera records only
            three channels, so spectra are reconstructed (the smoothest that fits): narrow-band light such as LEDs and
            neon is approximated.
          </p>
        )}
      </Section>

      <Section title="Expose" aside={stops(s.exposure_ev) + " EV"}>
        <Slider
          label="Exposure"
          value={s.exposure_ev}
          min={-4}
          max={4}
          step={1 / 3}
          defaultValue={d.exposure_ev}
          format={(v) => `${stops(v)} stops`}
          marks={[0]}
          onChange={(v) => set("exposure_ev", v)}
          hint="Exposure relative to the camera's meter. Overexposing film lowers grain and contrast; underexposing makes muddy, grainy shadows."
        />
        <div className="row">
          <span className="row-label" title="The speed you rated the film at. Above box speed = underexposed.">Rated EI</span>
          <select value={ei} onChange={(e) => set("ei", Number(e.target.value) === box ? null : Number(e.target.value))}>
            {eiOptions.map((v) => (
              <option key={v} value={v}>
                {v} {v === box ? "(box)" : `(${v > box ? "+" : ""}${Math.log2(v / box)})`}
              </option>
            ))}
          </select>
        </div>
        {suggestPush !== 0 && Math.round(s.push) !== suggestPush && (
          <button className="hint-btn" onClick={() => set("push", Math.max(-2, Math.min(3, suggestPush)))}>
            Rated {suggestPush > 0 ? `${suggestPush} stop${suggestPush > 1 ? "s" : ""} over` : `${-suggestPush} under`} box —{" "}
            {suggestPush > 0 ? "push" : "pull"} {Math.abs(suggestPush)}?
          </button>
        )}
        <div className="row">
          <span className="row-label" title={bw ? "Contrast filter on the lens: changes how colours turn into greys" : "Colour-conversion filter on the lens"}>
            Lens filter
          </span>
          <select value={filters.includes(s.lens_filter) ? s.lens_filter : "none"} onChange={(e) => set("lens_filter", e.target.value)}>
            {filters.map((f) => (
              <option key={f} value={f}>
                {FILTER_LABELS[f] ?? f}
              </option>
            ))}
          </select>
        </div>
        <Toggle label="Auto-meter" checked={s.auto_meter} onChange={(v) => set("auto_meter", v)} hint="Ignore the camera's exposure and re-meter the frame (centre-weighted)" />
        <Slider
          label="Bloom"
          value={s.bloom}
          min={0}
          max={3}
          step={0.05}
          defaultValue={d.bloom}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={(v) => set("bloom", v)}
        />
        <Slider
          label="Light source brightness"
          value={s.highlight_boost}
          min={1}
          max={64}
          step={1}
          scale="log"
          defaultValue={d.highlight_boost}
          format={(v) => `×${v < 10 ? v.toFixed(1) : Math.round(v)}`}
          onChange={(v) => set("highlight_boost", v)}
          hint="How much brighter than the sensor's clipping point fully blown light sources really were. Drives halation around lights."
        />
      </Section>

      <Section title="Halation" aside={s.halation === 0 ? "off" : `${Math.round(s.halation * 100)}%`}>
        <Slider
          label="Amount"
          value={s.halation}
          min={0}
          max={5}
          step={0.05}
          defaultValue={d.halation}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={(v) => set("halation", v)}
          hint="Light reflecting off the film base back into the emulsion. 100% = the stock's physical value."
        />
        <Slider
          label="Size"
          value={s.halation_size}
          min={0.25}
          max={4}
          step={0.05}
          scale="log"
          defaultValue={d.halation_size}
          format={(v) => `×${v.toFixed(2)}`}
          onChange={(v) => set("halation_size", v)}
          hint="Radius of the glow. Physically set by the base thickness; larger reads as a softer, wider halo."
        />
        <Slider
          label="Threshold"
          value={s.halation_threshold}
          min={0}
          max={6}
          step={0.25}
          defaultValue={d.halation_threshold}
          format={(v) => (v === 0 ? "all light" : `+${v.toFixed(2)} stops`)}
          onChange={(v) => set("halation_threshold", v)}
          hint="Creative: only light this many stops above grey causes halation, so it stays around light sources and off bright walls and skies."
        />
        {!bw && (
          <>
            <div className="row">
              <span className="row-label" title="Which film layers the reflected light re-exposes, i.e. the colour of the halo">
                Colour
              </span>
              <div className="swatches">
                {info.halation_colors.map((c) => (
                  <button
                    key={c}
                    className={`swatch swatch-${c}${s.halation_color === c ? " active" : ""}`}
                    title={HALATION_INFO[c] ?? c}
                    aria-label={c}
                    aria-pressed={s.halation_color === c}
                    onClick={() => {
                      set("halation_color", c);
                      if (c === "custom" && !s.halation_layers) set("halation_layers", [1, 0.2, 0]);
                    }}
                  >
                    {c === "stock" ? "S" : c === "custom" ? "…" : ""}
                  </button>
                ))}
              </div>
            </div>
            {s.halation_color === "custom" &&
              (["Red layer", "Green layer", "Blue layer"] as const).map((label, i) => (
                <Slider
                  key={label}
                  label={label}
                  value={(s.halation_layers ?? [1, 0.2, 0])[i]}
                  min={0}
                  max={1}
                  step={0.01}
                  defaultValue={[1, 0.2, 0][i]}
                  format={(v) => `${Math.round(v * 100)}%`}
                  onChange={(v) => {
                    const l = [...(s.halation_layers ?? [1, 0.2, 0])];
                    l[i] = v;
                    set("halation_layers", l);
                  }}
                />
              ))}
            <p className="note">{HALATION_INFO[s.halation_color]}</p>
          </>
        )}
      </Section>

      {isVideo && (
        <Section title="Motion" aside={s.video_fps > 0 ? `${s.video_fps} fps` : s.gate_weave || s.flicker ? "camera" : "steady"}>
          <div className="row">
            <span className="row-label" title="The film camera's frame rate. Each frame averages the video frames during its 180° shutter opening: the rate's own motion blur and stutter. Playback speed and sound stay the same.">
              Frame rate
            </span>
            <select value={String(s.video_fps)} onChange={(e) => set("video_fps", Number(e.target.value))}>
              <option value="0">Keep the video's</option>
              <option value="24">24 fps · Super 8 sound</option>
              <option value="18">18 fps · Super 8 silent</option>
              <option value="16">16 fps · Regular 8</option>
            </select>
          </div>
          <Slider
            label="Gate weave"
            value={s.gate_weave}
            min={0}
            max={3}
            step={0.05}
            defaultValue={d.gate_weave}
            format={(v) => (v === 0 ? "off" : `${Math.round(v * 100)}%`)}
            onChange={(v) => set("gate_weave", v)}
            hint="Frame jitter from film moving through the camera gate: a slow side-to-side wander and small frame-to-frame jumps. 100% = a typical Super 8 camera. It's a distance on the film, so it shows most on small formats."
          />
          <Slider
            label="Flicker"
            value={s.flicker}
            min={0}
            max={3}
            step={0.05}
            defaultValue={d.flicker}
            format={(v) => (v === 0 ? "off" : `${Math.round(v * 100)}%`)}
            onChange={(v) => set("flicker", v)}
            hint="Brightness jitter from frame to frame: a small camera's motor never runs at exactly the same speed, so each frame's exposure differs a little. 100% = a typical Super 8 camera (about ±0.05 stops)."
          />
          <p className="note">
            {s.gate_weave === 0 && s.flicker === 0 && s.video_fps === 0
              ? "For a home-movie look: Super 8 under Film, 18 fps, and some weave and flicker."
              : "Weave is a distance on the film: strong on Super 8, subtle on 16mm, barely visible on 35mm; the picture is zoomed in slightly to hide the moving frame edge. Step frames (, .) to see the motion."}
          </p>
        </Section>
      )}

      <Section title="Develop" aside={s.push === 0 ? "normal" : `${s.push > 0 ? "push" : "pull"} ${Math.abs(s.push)}`}>
        <Slider
          label="Push / pull"
          value={s.push}
          min={-2}
          max={3}
          step={1}
          defaultValue={d.push}
          format={(v) => (v === 0 ? "Normal" : `${v > 0 ? "+" : "−"}${Math.abs(v)} stop${Math.abs(v) > 1 ? "s" : ""}`)}
          marks={[0]}
          onChange={(v) => set("push", v)}
          hint="Longer development raises contrast and fog and recovers some shadow speed."
        />
        <div className="devtime">
          {dev.label} · <b>{dev.times[String(Math.round(s.push))] ?? "—"}</b>
        </div>
      </Section>

      <Section title="Grain" aside={s.grain === "true" ? (bw ? "silver grains" : "dye clouds") : s.grain}>
        <div className="row">
          <span className="row-label">Final render</span>
          <Segmented
            small
            value={s.grain}
            onChange={(v) => set("grain", v)}
            options={[
              { value: "true", label: "True", title: bw ? "Grain-level simulation (opaque silver grains)" : "Grain-level simulation (counted dye clouds)" },
              { value: "fast", label: "Fast", title: "Statistically equivalent correlated noise" },
              { value: "off", label: "Off" },
            ]}
          />
        </div>
        <div className="row">
          <span className="row-label">Seed</span>
          <span className="mono">{s.seed}</span>
          <button className="ghost" onClick={onReroll} title="New random grain pattern">
            Re-roll
          </button>
        </div>
        <p className="note">Preview uses fast grain. Use the loupe (L) to inspect true grain at 100–400 %.</p>
      </Section>

      <Section title="Scan" aside={SCANNER_INFO[s.scan.scanner]?.label ?? s.scan.scanner}>
        <div className="row">
          <span className="row-label" title="The lab scanner's rendering taste">Scanner</span>
          <Segmented
            small
            value={s.scan.scanner}
            onChange={(v) => set("scan.scanner", v)}
            options={info.scanners.map((k) => ({ value: k, label: SCANNER_INFO[k]?.label ?? k, title: SCANNER_INFO[k]?.title }))}
          />
        </div>
        {!bw && (
        <div className="row">
          <span className="row-label" title="Lab auto removes most of the light's colour cast like a lab; As film keeps the film's physical cast">Colour</span>
          <Segmented
            small
            value={s.scan.inversion}
            onChange={(v) => set("scan.inversion", v)}
            options={[
              { value: "auto", label: "Lab auto", title: "Neutralise the light's cast like a lab scanner (default)" },
              { value: "fixed", label: "As film", title: "Keep the film's physical colour cast" },
            ]}
          />
        </div>
        )}
        <Toggle label="Auto exposure" checked={s.scan.auto_exposure} onChange={(v) => set("scan.auto_exposure", v)} hint="Normalise brightness like a lab scan" />
        <Slider label="Brightness" value={s.scan.exposure_ev} min={-2} max={2} step={1 / 6} defaultValue={d.scan.exposure_ev} format={(v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`} marks={[0]} onChange={(v) => set("scan.exposure_ev", v)} />
        {!bw && (<>
        <Slider
          label="White balance"
          value={s.scan.wb_kelvin}
          min={2500}
          max={12000}
          step={50}
          scale="log"
          defaultValue={d.scan.wb_kelvin}
          format={(v) => `${Math.round(v / 50) * 50} K`}
          marks={[3200, 5500]}
          onChange={(v) => set("scan.wb_kelvin", v)}
          hint="Light colour to neutralise. Lower = cooler result."
        />
        <Slider label="Tint" value={s.scan.tint} min={-10} max={10} step={0.5} defaultValue={d.scan.tint} format={(v) => (v > 0 ? `+${v} M` : v < 0 ? `${-v} G` : "0")} marks={[0]} onChange={(v) => set("scan.tint", v)} />
        </>)}
        <Slider label="Contrast" value={s.scan.contrast} min={0.6} max={1.6} step={0.02} defaultValue={d.scan.contrast} format={(v) => v.toFixed(2)} onChange={(v) => set("scan.contrast", v)} />
        {!bw && <Slider label="Saturation" value={s.scan.saturation} min={0} max={2} step={0.02} defaultValue={d.scan.saturation} format={(v) => `${Math.round(v * 100)}%`} onChange={(v) => set("scan.saturation", v)} />}
        <Slider label="Black point" value={s.scan.black_point} min={0} max={1.5} step={0.02} defaultValue={d.scan.black_point} format={(v) => v.toFixed(2)} onChange={(v) => set("scan.black_point", v)} hint="How much of the film base fog the scanner removes" />
      </Section>
    </div>
  );
}
