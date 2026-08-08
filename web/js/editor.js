// editor.js — an interactive piano-roll editor on a canvas.
//
// Two things happen here that are worth calling out:
//
// 1. It is a plain <canvas>, not a thousand DOM nodes. A few hundred notes as
//    divs makes dragging visibly stutter; redrawing a canvas does not.
//
// 2. Every mutation goes through `commit()`, which snapshots state onto an undo
//    stack first. Undo is not a nice-to-have in an editor — without it, people
//    are afraid to experiment, and an editor nobody experiments in is pointless.

import { cloneMidi, recomputeExtent } from "./midi.js";

const TRACK_COLORS = ["#7c9cff", "#4ade80", "#fbbf24", "#f472b6", "#22d3ee", "#a78bfa"];
const RULER_H = 26;
const MIN_ROW = 5;
const EDGE = 6;               // px hit-zone for the resize handle

export class PianoRollEditor {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.midi = null;
    this.activeTrack = 0;
    this.selection = new Set();       // indices into the active track's notes
    this.barRange = null;             // [startBar, endBar) for regeneration
    this.undoStack = [];
    this.redoStack = [];
    this.readOnly = false;
    this.onChange = opts.onChange || (() => {});
    this.onSelectBars = opts.onSelectBars || (() => {});

    this.snap = 1 / 4;                // quantise to 16th notes while dragging
    this._drag = null;

    this._bind();
  }

  // -- state ---------------------------------------------------------------

  load(midi) {
    this.midi = midi;
    this.activeTrack = 0;
    this.selection.clear();
    this.barRange = null;
    this.undoStack = [];
    this.redoStack = [];
    this.draw();
    this.onChange();
  }

  commit() {
    if (!this.midi) return;
    this.undoStack.push(cloneMidi(this.midi));
    if (this.undoStack.length > 60) this.undoStack.shift();
    this.redoStack = [];
  }

  undo() {
    if (!this.undoStack.length) return;
    this.redoStack.push(cloneMidi(this.midi));
    this.midi = this.undoStack.pop();
    this.selection.clear();
    this.draw();
    this.onChange();
  }

  redo() {
    if (!this.redoStack.length) return;
    this.undoStack.push(cloneMidi(this.midi));
    this.midi = this.redoStack.pop();
    this.selection.clear();
    this.draw();
    this.onChange();
  }

  get track() {
    return this.midi?.tracks[this.activeTrack] || null;
  }

  setActiveTrack(i) {
    this.activeTrack = i;
    this.selection.clear();
    this.draw();
  }

  deleteSelected() {
    const tr = this.track;
    if (!tr || !this.selection.size) return;
    this.commit();
    const keep = tr.notes.filter((_, i) => !this.selection.has(i));
    tr.notes = keep;
    this.selection.clear();
    recomputeExtent(this.midi);
    this.draw();
    this.onChange();
  }

  transposeSelected(semitones) {
    const tr = this.track;
    if (!tr || !this.selection.size) return;
    this.commit();
    for (const i of this.selection) {
      tr.notes[i].pitch = Math.max(0, Math.min(127, tr.notes[i].pitch + semitones));
    }
    this.draw();
    this.onChange();
  }

  // -- geometry ------------------------------------------------------------

  _metrics() {
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    const rollH = H - RULER_H;

    let lo = 48, hi = 72;
    const all = this.midi ? this.midi.tracks.flatMap(t => t.notes.map(n => n.pitch)) : [];
    if (all.length) {
      lo = Math.max(0, Math.min(...all) - 2);
      hi = Math.min(127, Math.max(...all) + 2);
    }
    if (hi - lo < 11) { const c = (hi + lo) >> 1; lo = Math.max(0, c - 6); hi = lo + 12; }

    const rows = hi - lo + 1;
    const rowH = Math.max(MIN_ROW, rollH / rows);
    const total = Math.max(this.midi?.maxTick || 1, (this.midi?.division || 480) * 4);
    return { W, H, rollH, lo, hi, rows, rowH, total, scaleX: W / total };
  }

  _tickAt(x) { return x / this._metrics().scaleX; }
  _pitchAt(y) {
    const m = this._metrics();
    return Math.round(m.hi - (y - RULER_H) / m.rowH);
  }
  _quantum() { return (this.midi?.division || 480) * this.snap; }
  _snapTick(t) { const q = this._quantum(); return Math.max(0, Math.round(t / q) * q); }

  _hit(x, y) {
    const tr = this.track;
    if (!tr) return null;
    const m = this._metrics();
    for (let i = tr.notes.length - 1; i >= 0; i--) {
      const n = tr.notes[i];
      const nx = n.start * m.scaleX;
      const nw = Math.max(3, n.duration * m.scaleX);
      const ny = RULER_H + (m.hi - n.pitch) * m.rowH;
      if (x >= nx && x <= nx + nw && y >= ny && y <= ny + m.rowH) {
        return { index: i, edge: x > nx + nw - EDGE };
      }
    }
    return null;
  }

  // -- drawing -------------------------------------------------------------

  draw() {
    const c = this.canvas, g = this.ctx;
    const dpr = window.devicePixelRatio || 1;
    const W = c.clientWidth, H = c.clientHeight;
    c.width = W * dpr; c.height = H * dpr;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, H);

    if (!this.midi) {
      g.fillStyle = "#9aa3b2"; g.font = "13px system-ui"; g.textAlign = "center";
      g.fillText("Nothing loaded.", W / 2, H / 2);
      return;
    }

    const m = this._metrics();
    const ticksPerBar = this.midi.division * 4;

    // black-key shading
    g.fillStyle = "rgba(255,255,255,.032)";
    for (let p = m.lo; p <= m.hi; p++) {
      if ([1, 3, 6, 8, 10].includes(p % 12)) {
        g.fillRect(0, RULER_H + (m.hi - p) * m.rowH, W, m.rowH);
      }
    }

    // selected bar range highlight, drawn under the notes
    if (this.barRange) {
      const [a, b] = this.barRange;
      g.fillStyle = "rgba(124,156,255,.13)";
      g.fillRect(a * ticksPerBar * m.scaleX, RULER_H,
                 (b - a) * ticksPerBar * m.scaleX, m.rollH);
    }

    // grid
    for (let t = 0, bar = 0; t <= m.total; t += ticksPerBar, bar++) {
      const x = Math.round(t * m.scaleX) + 0.5;
      g.strokeStyle = "rgba(255,255,255,.09)";
      g.beginPath(); g.moveTo(x, RULER_H); g.lineTo(x, H); g.stroke();
      g.strokeStyle = "rgba(255,255,255,.035)";
      for (let k = 1; k < 4; k++) {
        const bx = Math.round((t + k * this.midi.division) * m.scaleX) + 0.5;
        g.beginPath(); g.moveTo(bx, RULER_H); g.lineTo(bx, H); g.stroke();
      }
    }

    // ruler
    g.fillStyle = "rgba(255,255,255,.04)";
    g.fillRect(0, 0, W, RULER_H);
    g.fillStyle = "#9aa3b2"; g.font = "10px system-ui"; g.textAlign = "left";
    for (let t = 0, bar = 1; t <= m.total; t += ticksPerBar, bar++) {
      g.fillText(String(bar), t * m.scaleX + 4, 16);
    }
    if (this.barRange) {
      const [a, b] = this.barRange;
      g.fillStyle = "rgba(124,156,255,.35)";
      g.fillRect(a * ticksPerBar * m.scaleX, 0,
                 (b - a) * ticksPerBar * m.scaleX, RULER_H);
    }

    // inactive tracks first, dimmed, so the active one reads clearly
    this.midi.tracks.forEach((tr, ti) => {
      if (ti === this.activeTrack) return;
      g.fillStyle = TRACK_COLORS[ti % TRACK_COLORS.length];
      g.globalAlpha = 0.22;
      for (const n of tr.notes) {
        g.fillRect(n.start * m.scaleX, RULER_H + (m.hi - n.pitch) * m.rowH,
                   Math.max(2, n.duration * m.scaleX), Math.max(2, m.rowH * .8));
      }
    });
    g.globalAlpha = 1;

    const tr = this.track;
    if (tr) {
      const base = TRACK_COLORS[this.activeTrack % TRACK_COLORS.length];
      tr.notes.forEach((n, i) => {
        const x = n.start * m.scaleX;
        const w = Math.max(3, n.duration * m.scaleX);
        const y = RULER_H + (m.hi - n.pitch) * m.rowH;
        const h = Math.max(3, m.rowH * .82);
        g.fillStyle = this.selection.has(i) ? "#ffffff" : base;
        g.fillRect(x, y, w, h);
        if (this.selection.has(i)) {
          g.strokeStyle = base; g.lineWidth = 1.5;
          g.strokeRect(x + .5, y + .5, w - 1, h - 1);
        }
      });
    }
  }

  // -- interaction ---------------------------------------------------------

  _bind() {
    const c = this.canvas;

    c.addEventListener("mousedown", e => {
      if (!this.midi) return;
      const r = c.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;

      // ruler drag = select a bar range for regeneration
      if (y < RULER_H) {
        const ticksPerBar = this.midi.division * 4;
        const bar = Math.floor(this._tickAt(x) / ticksPerBar);
        this._drag = { kind: "bars", anchor: bar };
        this.barRange = [bar, bar + 1];
        this.draw();
        this.onSelectBars(this.barRange);
        return;
      }
      if (this.readOnly) return;

      const hit = this._hit(x, y);
      if (hit) {
        if (e.shiftKey) {
          this.selection.has(hit.index) ? this.selection.delete(hit.index)
                                        : this.selection.add(hit.index);
          this.draw();
          return;
        }
        if (!this.selection.has(hit.index)) {
          this.selection.clear();
          this.selection.add(hit.index);
        }
        this.commit();
        this._drag = {
          kind: hit.edge ? "resize" : "move",
          startX: x, startY: y,
          origin: [...this.selection].map(i => ({ i, ...this.track.notes[i] })),
        };
      } else {
        // empty space: draw a new note one beat long
        const tr = this.track;
        if (!tr) return;
        this.commit();
        const start = this._snapTick(this._tickAt(x));
        const pitch = Math.max(0, Math.min(127, this._pitchAt(y)));
        tr.notes.push({ start, duration: this.midi.division, pitch, velocity: 80 });
        tr.notes.sort((a, b) => a.start - b.start);
        const idx = tr.notes.findIndex(n => n.start === start && n.pitch === pitch);
        this.selection.clear();
        this.selection.add(idx);
        recomputeExtent(this.midi);
        this._drag = {
          kind: "resize", startX: x, startY: y,
          origin: [{ i: idx, ...tr.notes[idx] }],
        };
        this.draw();
        this.onChange();
      }
      this.draw();
    });

    window.addEventListener("mousemove", e => {
      if (!this._drag || !this.midi) return;
      const r = c.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const m = this._metrics();

      if (this._drag.kind === "bars") {
        const ticksPerBar = this.midi.division * 4;
        const bar = Math.max(0, Math.floor(this._tickAt(x) / ticksPerBar));
        const a = Math.min(this._drag.anchor, bar), b = Math.max(this._drag.anchor, bar) + 1;
        this.barRange = [a, b];
        this.draw();
        this.onSelectBars(this.barRange);
        return;
      }

      const dt = this._snapTick(Math.abs(x - this._drag.startX)) * Math.sign(x - this._drag.startX);
      const dp = Math.round((this._drag.startY - y) / m.rowH);
      const tr = this.track;

      for (const o of this._drag.origin) {
        const n = tr.notes[o.i];
        if (!n) continue;
        if (this._drag.kind === "move") {
          n.start = Math.max(0, this._snapTick(o.start + dt));
          n.pitch = Math.max(0, Math.min(127, o.pitch + dp));
        } else {
          n.duration = Math.max(this._quantum() / 2, this._snapTick(o.duration + dt) || this._quantum());
        }
      }
      recomputeExtent(this.midi);
      this.draw();
    });

    window.addEventListener("mouseup", () => {
      if (!this._drag) return;
      const wasEdit = this._drag.kind !== "bars";
      this._drag = null;
      if (wasEdit) {
        this.track?.notes.sort((a, b) => a.start - b.start);
        this.onChange();
        this.draw();
      }
    });

    c.addEventListener("mousemove", e => {
      if (this._drag || this.readOnly) return;
      const r = c.getBoundingClientRect();
      const y = e.clientY - r.top;
      if (y < RULER_H) { c.style.cursor = "col-resize"; return; }
      const hit = this._hit(e.clientX - r.left, y);
      c.style.cursor = hit ? (hit.edge ? "ew-resize" : "move") : "crosshair";
    });

    window.addEventListener("keydown", e => {
      if (!this.midi || this.readOnly) return;
      if (document.activeElement?.tagName === "INPUT") return;
      const meta = e.ctrlKey || e.metaKey;
      if (meta && e.key.toLowerCase() === "z") {
        e.preventDefault();
        e.shiftKey ? this.redo() : this.undo();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        this.deleteSelected();
      } else if (e.key === "ArrowUp")   { e.preventDefault(); this.transposeSelected(e.shiftKey ? 12 : 1); }
      else if (e.key === "ArrowDown")   { e.preventDefault(); this.transposeSelected(e.shiftKey ? -12 : -1); }
      else if (meta && e.key.toLowerCase() === "a") {
        e.preventDefault();
        this.track?.notes.forEach((_, i) => this.selection.add(i));
        this.draw();
      }
    });

    new ResizeObserver(() => this.draw()).observe(c);
  }
}

export { TRACK_COLORS };
