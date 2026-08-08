// app.js — wiring. Three views, one model behind all of them.

import { parseMidi, midiBlob, cloneMidi, recomputeExtent } from "./midi.js";
import { PianoRollEditor, TRACK_COLORS } from "./editor.js";

const $ = id => document.getElementById(id);
const API = "";

let mode = "new";
let selectedTags = {};
let lastBlob = null;      // most recent result, for "Open in editor"
let lastURL = null;
let editURL = null;
let familiesList = [];

// ---------------------------------------------------------------------------
// view switching
// ---------------------------------------------------------------------------

document.querySelectorAll("nav button").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll("nav button").forEach(x => x.classList.remove("on"));
    b.classList.add("on");
    document.querySelectorAll(".view").forEach(v => v.classList.remove("on"));
    $("view-" + b.dataset.view).classList.add("on");
    if (b.dataset.view === "history") loadHistory();
    if (b.dataset.view === "editor") editor.draw();
  };
});

function showView(name) {
  document.querySelector(`nav button[data-view="${name}"]`).click();
}

// ---------------------------------------------------------------------------
// who am I
// ---------------------------------------------------------------------------

async function loadUser() {
  try {
    const u = await (await fetch(API + "/auth/me")).json();
    const el = $("user");
    if (u.anonymous) {
      el.innerHTML = u.oauth_available
        ? `<span>Not signed in</span><a class="mini" style="text-decoration:none;padding:5px 10px" href="/auth/login">Sign in with Hugging Face</a>`
        : `<span title="Sign-in is not configured on this server">Anonymous session</span>`;
    } else {
      el.innerHTML =
        (u.avatar ? `<img src="${u.avatar}" alt="">` : "") +
        `<span>${u.name}</span><a href="/auth/logout">Sign out</a>`;
    }
  } catch { /* server down; the rest of the page will say so */ }
}

// ---------------------------------------------------------------------------
// generate view
// ---------------------------------------------------------------------------

$("guidance").oninput    = e => $("gVal").textContent = (+e.target.value).toFixed(1);
$("temperature").oninput = e => $("tVal").textContent = (+e.target.value).toFixed(2);
$("length").oninput      = e => $("lVal").textContent = e.target.value;

document.querySelectorAll(".tab").forEach(tab => {
  tab.onclick = () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("on"));
    tab.classList.add("on");
    mode = tab.dataset.mode;
    $("uploadBox").style.display = mode === "new" ? "none" : "block";
    $("familyBox").style.display = mode === "continue" ? "none" : "block";
    $("familyLabel").textContent =
      mode === "add-track" ? "Instrument to write" : "Instrument to open with";
  };
});

async function loadTags() {
  try {
    const r = await fetch(API + "/tags");
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    familiesList = d.families;

    $("family").innerHTML = d.families
      .map(f => `<option value="${f}">${f.replace(/_/g, " ")}</option>`).join("");

    const box = $("tagBox");
    box.innerHTML = "";
    const namespaces = d.namespaces || {};

    if (!Object.keys(namespaces).length) {
      box.innerHTML = '<p class="hint">This model was trained without tags, ' +
                      'so there is nothing to steer with.</p>';
      return;
    }

    for (const [ns, values] of Object.entries(namespaces)) {
      const label = document.createElement("label");
      // Tags are genuinely optional — control_dropout during training means the
      // model works fine with none selected. Say so, or people assume they must pick.
      label.innerHTML = `${ns} <span class="opt">— optional</span>`;
      box.appendChild(label);

      const chips = document.createElement("div");
      chips.className = "chips";
      values.forEach(v => {
        const c = document.createElement("div");
        c.className = "chip";
        c.textContent = v.replace(/_/g, " ");
        c.onclick = () => {
          if (selectedTags[ns] === v) {
            delete selectedTags[ns];
            c.classList.remove("on");
          } else {
            chips.querySelectorAll(".chip").forEach(x => x.classList.remove("on"));
            selectedTags[ns] = v;
            c.classList.add("on");
          }
        };
        chips.appendChild(c);
      });
      box.appendChild(chips);
    }
  } catch {
    // A 503 here means the server started without a checkpoint. Say exactly
    // what to do about it — "Service Unavailable" tells the user nothing.
    $("status").className = "status err";
    $("status").innerHTML =
      "<strong>No model loaded on the server.</strong><br>" +
      "Run <code>python scripts/run_demo.py</code> to train a demo model " +
      "(~60s), then restart the server. Check the server's startup output for " +
      "the exact path it looked in.";
    $("go").disabled = true;
    $("regen").disabled = true;
  }
}

function setBusy(on, msg, statusEl = "status", btn = "go") {
  $(btn).disabled = on;
  $(statusEl).className = "status";
  $(statusEl).innerHTML = on ? `<span class="spin"></span>${msg}` : "";
}

function drawResult(canvas, legendEl, midi) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const notes = midi.tracks.flatMap((t, ti) => t.notes.map(n => ({ ...n, ti })));
  if (!notes.length) {
    g.fillStyle = "#9aa3b2"; g.font = "13px system-ui"; g.textAlign = "center";
    g.fillText("The model produced no playable notes.", W / 2, H / 2 - 8);
    g.fillText("Try a longer length, or train for more steps.", W / 2, H / 2 + 12);
    if (legendEl) legendEl.innerHTML = "";
    return;
  }

  const ps = notes.map(n => n.pitch);
  const lo = Math.max(0, Math.min(...ps) - 2), hi = Math.min(127, Math.max(...ps) + 2);
  const rowH = H / (hi - lo + 1);
  const scaleX = W / midi.maxTick;

  g.fillStyle = "rgba(255,255,255,.03)";
  for (let p = lo; p <= hi; p++) {
    if ([1, 3, 6, 8, 10].includes(p % 12)) g.fillRect(0, (hi - p) * rowH, W, rowH);
  }
  g.strokeStyle = "rgba(255,255,255,.055)";
  for (let t = 0; t <= midi.maxTick; t += midi.division * 4) {
    const x = Math.round(t * scaleX) + .5;
    g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke();
  }
  g.globalAlpha = .88;
  for (const n of notes) {
    g.fillStyle = TRACK_COLORS[n.ti % TRACK_COLORS.length];
    g.fillRect(n.start * scaleX, (hi - n.pitch) * rowH,
               Math.max(1.5, n.duration * scaleX), Math.max(1.6, rowH * .78));
  }
  g.globalAlpha = 1;

  if (legendEl) {
    legendEl.innerHTML = midi.tracks.map((t, i) =>
      `<span><i style="background:${TRACK_COLORS[i % TRACK_COLORS.length]}"></i>${
        t.name || "track " + (i + 1)}</span>`
    ).join("") + `<span>${notes.length} notes</span>`;
  }
}

function attachPlayer(playerId, warnId, url) {
  if (customElements.get("midi-player")) {
    $(playerId).src = url;
    $(playerId).style.display = "block";
    if (warnId) $(warnId).innerHTML = "";
    return true;
  }
  $(playerId).style.display = "none";
  if (warnId) {
    $(warnId).innerHTML =
      '<div class="warn">Audio playback unavailable — the player library could ' +
      "not be reached (no internet, or a blocked CDN). The piano roll still " +
      "shows what was generated, and Download works.</div>";
  }
  return false;
}

async function generate() {
  const guidance = +$("guidance").value;
  const temperature = +$("temperature").value;
  const maxNew = +$("length").value;
  const family = $("family").value;

  let res;
  try {
    if (mode === "new") {
      setBusy(true, "Composing…");
      res = await fetch(API + "/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tags: selectedTags, family,
                               max_new_tokens: maxNew, temperature, guidance }),
      });
    } else {
      const f = $("file").files[0];
      if (!f) {
        $("status").className = "status err";
        $("status").textContent = "Choose a MIDI file first.";
        return;
      }
      setBusy(true, mode === "continue" ? "Finishing your piece…" : `Writing a ${family} part…`);
      const fd = new FormData();
      fd.append("file", f);
      fd.append("tags", JSON.stringify(selectedTags));
      fd.append("max_new_tokens", maxNew);
      fd.append("temperature", temperature);
      fd.append("guidance", guidance);
      if (mode === "add-track") fd.append("family", family);
      res = await fetch(API + "/" + mode, { method: "POST", body: fd });
    }

    if (!res.ok) throw new Error((await res.text()).slice(0, 300));

    lastBlob = await res.blob();
    const midi = parseMidi(await lastBlob.arrayBuffer());

    if (lastURL) URL.revokeObjectURL(lastURL);
    lastURL = URL.createObjectURL(lastBlob);

    $("roll").style.display = "block";
    $("empty").style.display = "none";
    drawResult($("roll"), $("legend"), midi);
    attachPlayer("player", "playerWarn", lastURL);

    const dl = $("download");
    dl.href = lastURL;
    dl.download = (mode === "add-track" ? `with_${family}` : mode) + ".mid";
    dl.style.display = "inline-block";
    $("toEditor").style.display = "inline-block";

    setBusy(false);
    $("status").className = "status ok";
    const n = midi.tracks.reduce((a, t) => a + t.notes.length, 0);
    $("status").textContent = n ? `Done — ${n} notes.` : "Done, but no playable notes.";
  } catch (e) {
    setBusy(false);
    $("status").className = "status err";
    $("status").textContent = String(e.message || e);
  }
}
$("go").onclick = generate;

// ---------------------------------------------------------------------------
// editor view
// ---------------------------------------------------------------------------

const editor = new PianoRollEditor($("editRoll"), {
  onChange: () => { refreshTrackSel(); refreshEditDownload(); },
  onSelectBars: () => updateBarInfo(),
});

function trackLabel(i) {
  const t = editor.midi?.tracks[i];
  if (!t) return `track ${i + 1}`;
  return t.name || (t.isDrum ? "drums" : `track ${i + 1}`);
}

function refreshTrackSel() {
  if (!editor.midi) return;
  const sel = $("trackSel");
  const cur = editor.activeTrack;
  sel.innerHTML = editor.midi.tracks.map((t, i) =>
    `<option value="${i}"${i === cur ? " selected" : ""}>${trackLabel(i)} (${t.notes.length})</option>`
  ).join("");
  $("editLegend").innerHTML = editor.midi.tracks.map((t, i) =>
    `<span style="${i === cur ? "color:var(--text)" : ""}">
       <i style="background:${TRACK_COLORS[i % TRACK_COLORS.length]}"></i>${trackLabel(i)}</span>`
  ).join("");
}

function refreshEditDownload() {
  if (!editor.midi) return;
  if (editURL) URL.revokeObjectURL(editURL);
  editURL = URL.createObjectURL(midiBlob(editor.midi));
  $("editDownload").href = editURL;
}

function loadIntoEditor(midi) {
  editor.load(midi);
  refreshTrackSel();
  refreshEditDownload();
  showView("editor");
}

$("toEditor").onclick = async () => {
  if (!lastBlob) return;
  loadIntoEditor(parseMidi(await lastBlob.arrayBuffer()));
};

$("editFile").onchange = async e => {
  const f = e.target.files[0];
  if (!f) return;
  try {
    loadIntoEditor(parseMidi(await f.arrayBuffer()));
    $("editStatus").className = "status ok";
    $("editStatus").textContent = `Loaded ${f.name}.`;
  } catch (err) {
    $("editStatus").className = "status err";
    $("editStatus").textContent = "Could not read that file: " + err.message;
  }
};

$("trackSel").onchange = e => {
  editor.setActiveTrack(+e.target.value);
  refreshTrackSel();
  updateBarInfo();                 // the label names a track, so it must follow
};

function updateBarInfo() {
  const r = editor.barRange;
  $("regen").disabled = !r;
  $("barInfo").textContent = r
    ? `Bars ${r[0] + 1}\u2013${r[1]} selected on \u201c${trackLabel(editor.activeTrack)}\u201d.`
    : "Drag across the numbered ruler to select bars.";
}
$("undo").onclick = () => editor.undo();
$("redo").onclick = () => editor.redo();
$("delSel").onclick = () => editor.deleteSelected();
$("snap").onchange = e => { editor.snap = +e.target.value; };

$("editPlay").onclick = () => {
  if (!editor.midi) return;
  refreshEditDownload();
  if (!attachPlayer("editPlayer", null, editURL)) {
    $("editStatus").className = "status err";
    $("editStatus").textContent =
      "Audio playback needs the CDN player, which is unreachable. Download instead.";
  }
};

// The feature that shows off the architecture: send the *edited* piece back and
// ask the model to rewrite only the selected bars of the selected track.
$("regen").onclick = async () => {
  if (!editor.midi || !editor.barRange) return;
  const [a, b] = editor.barRange;
  setBusy(true, `Rewriting bars ${a + 1}–${b} of ${trackLabel(editor.activeTrack)}…`,
          "editStatus", "regen");
  try {
    const fd = new FormData();
    fd.append("file", midiBlob(editor.midi), "edit.mid");
    fd.append("track_index", editor.activeTrack);
    fd.append("start_bar", a);
    fd.append("end_bar", b);
    fd.append("tags", JSON.stringify(selectedTags));
    fd.append("guidance", $("guidance").value);
    fd.append("temperature", $("temperature").value);

    const res = await fetch(API + "/regenerate-span", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.text()).slice(0, 300));

    const midi = parseMidi(await (await res.blob()).arrayBuffer());
    const keepTrack = Math.min(editor.activeTrack, midi.tracks.length - 1);

    editor.commit();                 // regeneration is undoable like any edit
    editor.midi = recomputeExtent(midi);
    editor.activeTrack = keepTrack;
    editor.selection.clear();
    editor.draw();
    refreshTrackSel();
    refreshEditDownload();

    setBusy(false, "", "editStatus", "regen");
    $("editStatus").className = "status ok";
    $("editStatus").textContent = "Rewritten. Ctrl+Z puts the old version back.";
  } catch (e) {
    setBusy(false, "", "editStatus", "regen");
    $("editStatus").className = "status err";
    $("editStatus").textContent = String(e.message || e);
  }
};

// ---------------------------------------------------------------------------
// history view
// ---------------------------------------------------------------------------

function when(ts) {
  const s = (Date.now() / 1000) - ts;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(ts * 1000).toLocaleDateString();
}

async function loadHistory() {
  const list = $("historyList");
  list.innerHTML = '<p class="hint">Loading…</p>';
  try {
    const d = await (await fetch(API + "/history")).json();

    $("historyNote").innerHTML = d.user.anonymous
      ? "You are not signed in, so this history belongs to this browser session. " +
        "Sign in to keep it — anything already here comes with you."
      : `Signed in as <strong>${d.user.name}</strong>.`;

    if (!d.items.length) {
      list.innerHTML = '<p class="hint">Nothing yet. Generate something and it will appear here.</p>';
      return;
    }

    list.innerHTML = "";
    for (const it of d.items) {
      const tags = Object.entries(it.tags).map(([k, v]) => `${k}: ${v}`).join(", ");
      const row = document.createElement("div");
      row.className = "hitem";
      row.innerHTML = `
        <div class="meta">
          <div class="title"><span class="badge">${it.mode}</span>${
            it.title || "(untitled)"}</div>
          <div class="sub">${when(it.created_at)} · ${it.n_notes} notes${
            tags ? " · " + tags : ""}</div>
        </div>
        <button class="mini" data-act="edit">Open in editor</button>
        <a class="mini" style="text-decoration:none" href="/history/${it.id}/midi"
           download="${(it.title || it.id)}.mid">Download</a>
        <button class="mini" data-act="rename">Rename</button>
        <button class="mini danger" data-act="del">Delete</button>`;

      row.querySelector('[data-act="edit"]').onclick = async () => {
        const buf = await (await fetch(`/history/${it.id}/midi`)).arrayBuffer();
        loadIntoEditor(parseMidi(buf));
      };
      row.querySelector('[data-act="rename"]').onclick = async () => {
        const title = prompt("Name this generation:", it.title || "");
        if (title === null) return;
        await fetch(`/history/${it.id}/rename`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title }),
        });
        loadHistory();
      };
      row.querySelector('[data-act="del"]').onclick = async () => {
        await fetch(`/history/${it.id}`, { method: "DELETE" });
        loadHistory();
      };
      list.appendChild(row);
    }
  } catch (e) {
    list.innerHTML = `<p class="hint">Could not load history: ${e.message}</p>`;
  }
}

// ---------------------------------------------------------------------------

loadUser();
loadTags();
