// midi.js — read and write Standard MIDI files in the browser.
//
// We need both directions. Reading, so the piano roll can draw whatever the
// server returns without depending on a CDN. Writing, so the editor can send
// the user's edits BACK to the server for /regenerate-span — the model has to
// see the edited piece, not the original.
//
// Deliberately minimal: note on/off, program change, tempo, and the meta events
// needed to keep the file valid. No SysEx round-tripping, no pitch bend. That
// covers everything this project produces.

export const DRUM_CHANNEL = 9;

// ---------------------------------------------------------------------------
// read
// ---------------------------------------------------------------------------

export function parseMidi(buffer) {
  const dv = new DataView(buffer);
  let p = 0;

  const u8  = () => dv.getUint8(p++);
  const u16 = () => { const v = dv.getUint16(p); p += 2; return v; };
  const u32 = () => { const v = dv.getUint32(p); p += 4; return v; };
  const str = n => { let s = ""; for (let i = 0; i < n; i++) s += String.fromCharCode(u8()); return s; };
  const vlq = () => { let v = 0, b; do { b = u8(); v = (v << 7) | (b & 0x7f); } while (b & 0x80); return v; };

  if (str(4) !== "MThd") throw new Error("not a MIDI file");
  u32();
  u16();                                   // format
  const nTracks = u16();
  const division = u16() || 480;           // ticks per quarter note

  const tracks = [];
  let tempo = 120;
  let maxTick = 0;

  for (let t = 0; t < nTracks && p + 8 <= dv.byteLength; t++) {
    if (str(4) !== "MTrk") break;
    // CAREFUL: `p + u32()` would be wrong. JavaScript evaluates the left
    // operand first, so `p` is captured BEFORE u32() advances it past the
    // length field — every chunk boundary lands 4 bytes early and only the
    // first track survives. Read the length into a variable first.
    const trackLen = u32();
    const end = p + trackLen;

    const notes = [];
    const open = new Map();
    let tick = 0, running = 0, program = 0, isDrum = false, name = "";

    while (p < end) {
      tick += vlq();
      let status = dv.getUint8(p);
      if (status & 0x80) { p++; running = status; } else { status = running; }
      const type = status & 0xf0, ch = status & 0x0f;

      if (status === 0xff) {
        const meta = u8();
        const len = vlq();
        if (meta === 0x51 && len === 3) {                  // set tempo
          const us = (dv.getUint8(p) << 16) | (dv.getUint8(p + 1) << 8) | dv.getUint8(p + 2);
          tempo = Math.round(60000000 / us);
        } else if (meta === 0x03) {                        // track name
          for (let i = 0; i < len; i++) name += String.fromCharCode(dv.getUint8(p + i));
        }
        p += len;
      } else if (status === 0xf0 || status === 0xf7) {
        const sysexLen = vlq();      // same evaluation-order trap as above
        p += sysexLen;
      } else if (type === 0x90 || type === 0x80) {
        const pitch = u8(), vel = u8();
        if (ch === DRUM_CHANNEL) isDrum = true;
        const key = pitch;
        if (type === 0x90 && vel > 0) {
          open.set(key, { tick, vel });
        } else {
          const o = open.get(key);
          if (o) {
            notes.push({ start: o.tick, duration: Math.max(1, tick - o.tick),
                         pitch, velocity: o.vel });
            open.delete(key);
            maxTick = Math.max(maxTick, tick);
          }
        }
      } else if (type === 0xc0) {
        program = u8();
      } else if (type === 0xd0) {
        p += 1;
      } else {
        p += 2;
      }
    }
    p = end;

    // Any note still held at end-of-track: close it rather than dropping it.
    for (const [pitch, o] of open) {
      notes.push({ start: o.tick, duration: division, pitch, velocity: o.vel });
    }

    if (notes.length) {
      notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
      tracks.push({ notes, program, isDrum, name: name || null });
    }
  }

  return { tracks, division, tempo, maxTick: maxTick || division * 4 };
}

// ---------------------------------------------------------------------------
// write
// ---------------------------------------------------------------------------

function vlqBytes(v) {
  const out = [v & 0x7f];
  v >>= 7;
  while (v > 0) { out.unshift((v & 0x7f) | 0x80); v >>= 7; }
  return out;
}

function chunk(id, bytes) {
  const out = [];
  for (const c of id) out.push(c.charCodeAt(0));
  const n = bytes.length;
  out.push((n >> 24) & 0xff, (n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff);
  return out.concat(bytes);
}

export function writeMidi(midi) {
  const { tracks, division = 480, tempo = 120 } = midi;
  const bytes = [];

  // header: format 1, nTracks + 1 (a conductor track carrying the tempo)
  const n = tracks.length + 1;
  bytes.push(...chunk("MThd", [
    0, 1,
    (n >> 8) & 0xff, n & 0xff,
    (division >> 8) & 0xff, division & 0xff,
  ]));

  const us = Math.round(60000000 / Math.max(1, tempo));
  bytes.push(...chunk("MTrk", [
    0, 0xff, 0x51, 3, (us >> 16) & 0xff, (us >> 8) & 0xff, us & 0xff,
    0, 0xff, 0x2f, 0,
  ]));

  tracks.forEach((track, i) => {
    const ch = track.isDrum ? DRUM_CHANNEL : (i < DRUM_CHANNEL ? i : i + 1) % 16;
    const ev = [];

    // `order` breaks ties at the same tick, and it must be EXPLICIT.
    //
    // Deriving it from the status byte looks clever and is wrong: program
    // change is 0xC0, note-on is 0x90, so sorting numerically puts the program
    // change AFTER the first note. Every parser then reads that opening note as
    // belonging to the default instrument, and splits the track in two — you
    // get "bass (1 note)" plus "bass (31 notes)" where you wrote one track.
    // Cost me a confusing hour; hence this comment.
    const META = 0, PROGRAM = 1, NOTE_OFF = 2, NOTE_ON = 3;

    if (track.name) {
      const nm = [...track.name].map(c => c.charCodeAt(0) & 0x7f);
      ev.push({ tick: 0, order: META, data: [0xff, 0x03, nm.length, ...nm] });
    }
    ev.push({ tick: 0, order: PROGRAM, data: [0xc0 | ch, (track.program || 0) & 0x7f] });

    for (const nte of track.notes) {
      const pitch = Math.max(0, Math.min(127, Math.round(nte.pitch)));
      const vel = Math.max(1, Math.min(127, Math.round(nte.velocity ?? 80)));
      const start = Math.max(0, Math.round(nte.start));
      const dur = Math.max(1, Math.round(nte.duration));
      ev.push({ tick: start, order: NOTE_ON, data: [0x90 | ch, pitch, vel] });
      ev.push({ tick: start + dur, order: NOTE_OFF, data: [0x80 | ch, pitch, 0] });
    }

    // Note-offs before note-ons at the same tick, or a repeated pitch gets
    // silently swallowed — the off from note A kills note B.
    ev.sort((a, b) => a.tick - b.tick || a.order - b.order);

    const out = [];
    let last = 0;
    for (const e of ev) {
      out.push(...vlqBytes(e.tick - last), ...e.data);
      last = e.tick;
    }
    out.push(0, 0xff, 0x2f, 0);
    bytes.push(...chunk("MTrk", out));
  });

  return new Uint8Array(bytes);
}

export function midiBlob(midi) {
  return new Blob([writeMidi(midi)], { type: "audio/midi" });
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

export function barCount(midi) {
  const ticksPerBar = midi.division * 4;   // 4/4 throughout; see README limits
  return Math.max(1, Math.ceil(midi.maxTick / ticksPerBar));
}

export function recomputeExtent(midi) {
  let max = 0;
  for (const t of midi.tracks) {
    for (const n of t.notes) max = Math.max(max, n.start + n.duration);
  }
  midi.maxTick = max || midi.division * 4;
  return midi;
}

export function cloneMidi(midi) {
  return {
    ...midi,
    tracks: midi.tracks.map(t => ({ ...t, notes: t.notes.map(n => ({ ...n })) })),
  };
}
