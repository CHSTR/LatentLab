/**
 * Sparkline Timeline Scrubber for Planner episodes.
 * Renders an inline drift curve + replan/switch event markers directly behind the playhead,
 * allowing researchers to scrub straight to failure spikes in one click.
 */
import { getPalette } from "../core/colors.js";

export class SparklineScrubber {
  constructor(canvas, { onChange }) {
    this.canvas = canvas;
    this.onChange = onChange;
    this.frames = [];
    this.index = 0;
    this._dragging = false;
    this._bind();
  }

  setData(frames, index = 0) {
    this.frames = frames || [];
    this.index = Math.max(0, Math.min(index, Math.max(0, this.frames.length - 1)));
    this.render();
  }

  setIndex(index) {
    this.index = Math.max(0, Math.min(index, Math.max(0, this.frames.length - 1)));
    this.render();
  }

  _pickFromEvent(ev) {
    const n = this.frames.length;
    if (n <= 1) return 0;
    const rect = this.canvas.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(rect.width, 1)));
    return Math.round(frac * (n - 1));
  }

  _bind() {
    this.canvas.addEventListener("pointerdown", (ev) => {
      this._dragging = true;
      this.canvas.setPointerCapture?.(ev.pointerId);
      const idx = this._pickFromEvent(ev);
      this.setIndex(idx);
      this.onChange?.(idx);
    });
    this.canvas.addEventListener("pointermove", (ev) => {
      if (!this._dragging) return;
      const idx = this._pickFromEvent(ev);
      if (idx !== this.index) {
        this.setIndex(idx);
        this.onChange?.(idx);
      }
    });
    const end = () => {
      this._dragging = false;
    };
    this.canvas.addEventListener("pointerup", end);
    this.canvas.addEventListener("pointercancel", end);
  }

  render() {
    const c = this.canvas;
    if (!c) return;
    const pal = getPalette();
    const rect = c.getBoundingClientRect();
    const W = Math.max(160, Math.round(rect.width || c.clientWidth || 500));
    const H = Math.max(32, Math.round(rect.height || c.clientHeight || 36));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    c.width = Math.round(W * dpr);
    c.height = Math.round(H * dpr);

    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const n = this.frames.length;
    if (!n) return;
    const xAt = (i) => (n === 1 ? W / 2 : 8 + (i / (n - 1)) * (W - 16));

    // Replan & switch vertical markers
    for (let i = 0; i < n; i++) {
      const f = this.frames[i];
      if (f.switched || f.system2) {
        ctx.fillStyle = pal.alert;
        ctx.globalAlpha = 0.28;
        ctx.fillRect(xAt(i) - 2, 0, 4, H);
        ctx.globalAlpha = 1;
      } else if (f.is_replan) {
        ctx.strokeStyle = pal.mode0;
        ctx.globalAlpha = 0.45;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(xAt(i), 2);
        ctx.lineTo(xAt(i), H - 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    // Drift sparkline curve
    const drifts = this.frames.map((f) => {
      const d = f.drift ?? f.latent_drift ?? null;
      return d !== null && Number.isFinite(Number(d)) ? Number(d) : null;
    });
    const finite = drifts.filter((v) => v !== null);
    if (finite.length >= 2) {
      const dMax = Math.max(...finite, 1e-6);
      const yAt = (v) => H - 5 - (v / dMax) * (H - 12);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        if (drifts[i] === null) continue;
        const x = xAt(i);
        const y = yAt(drifts[i]);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.strokeStyle = pal.imag;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Subtle fill beneath drift curve
      ctx.lineTo(xAt(n - 1), H - 4);
      ctx.lineTo(xAt(0), H - 4);
      ctx.closePath();
      ctx.fillStyle = pal.imag;
      ctx.globalAlpha = pal.light ? 0.12 : 0.15;
      ctx.fill();
      ctx.globalAlpha = 1;
    }

    // Active playhead
    const px = xAt(this.index);
    ctx.strokeStyle = pal.real;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();

    ctx.fillStyle = pal.real;
    ctx.beginPath();
    ctx.arc(px, H / 2, 4.2, 0, Math.PI * 2);
    ctx.fill();
  }
}
