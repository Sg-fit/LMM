"""FastAPI server — the same model behind every feature.

Endpoints
    GET  /                      the app
    GET  /health                is a model loaded
    GET  /tags                  tag chips + instrument families (from the model)
    POST /generate              write from scratch
    POST /continue              finish an unfinished piece
    POST /add-track             write a part for another instrument
    POST /regenerate-span       rewrite bars N-M of one track  (the editor)
    GET  /history               this user's past generations
    GET  /history/{id}/midi     download one
    POST /history/{id}/rename
    DEL  /history/{id}
    /auth/*                     sign in with Hugging Face (optional)

The model is loaded once at startup and kept on CPU. At ~25M parameters that is
interactive, which is exactly why the size was chosen: it means the whole thing
runs on a free Space with no GPU bill.

Run:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from api import auth, jobs, store
from api.auth import current_user
from lmm.checkpoint import load_checkpoint
from lmm.masking import fit_prompt, prompt_add_track, prompt_continue, split_prefix
from lmm.regions import apply_region, plan_region
from lmm.style import (MIN_FILES, RECOMMENDED_FILES, StyleVector,
                       evaluate_style, train_style)
from lmm.sample import generate, preset_kwargs
from lmm.tokenizer import FAMILIES
from lmm import transcribe

ROOT = Path(__file__).resolve().parents[1]

# Search order when LMM_CKPT is not set. Without the fallbacks, running
# `uvicorn` in a fresh terminal (PowerShell env vars are per-window) silently
# starts a server with no model, and every endpoint 503s with no clue why.
_CKPT_CANDIDATES = ["out/run1/last.pt", "out/demo/last.pt"]


def _find_checkpoint() -> Path:
    env = os.environ.get("LMM_CKPT")
    if env:
        return ROOT / env if not Path(env).is_absolute() else Path(env)
    for rel in _CKPT_CANDIDATES:
        if (ROOT / rel).exists():
            return ROOT / rel
    return ROOT / _CKPT_CANDIDATES[0]


CKPT = _find_checkpoint()
TOKENIZER_DIR = os.environ.get("LMM_TOKENIZER_DIR")
HF_REPO = os.environ.get("LMM_HF_REPO")
WEB_DIR = ROOT / "web"

app = FastAPI(title="Large Music Model")

# Signs the session cookie. On a Space, set LMM_SECRET in Settings -> Secrets;
# otherwise a random key is generated at boot, which is fine except that every
# restart silently logs everyone out.
app.add_middleware(
    SessionMiddleware,
    secret_key=os.environ.get("LMM_SECRET", secrets.token_urlsafe(32)),
    same_site="lax",           # must not be "strict", or the OAuth redirect
                               # back from huggingface.co arrives cookie-less
    https_only=bool(os.environ.get("SPACE_HOST")),
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
app.include_router(auth.router)

MODEL = TOK = None
STORE_OK = True


# --------------------------------------------------------------------------
# startup
# --------------------------------------------------------------------------


def _fetch_from_hub() -> Path | None:
    """Pull checkpoint + tokenizer from a Hugging Face model repo.

    Weights do not belong in git — tens of megabytes, changing every training
    run. The Space holds the code; a model repo holds the weights; this
    downloads them at boot and caches them on the Space's disk.
    """
    if not HF_REPO:
        return None
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("LMM_HF_REPO is set but huggingface_hub is not installed")
        return None
    print(f"downloading model from {HF_REPO} …")
    local = Path(snapshot_download(repo_id=HF_REPO))
    ckpt = local / "last.pt"
    return ckpt if ckpt.exists() else None


@app.on_event("startup")
def _load():
    global MODEL, TOK

    # History is a nice-to-have; generation is the product. If the database
    # cannot be opened, say so and carry on rather than refusing to boot.
    global STORE_OK
    try:
        store.init()
        STORE_OK = True
        print(f"history db: {store.DB_PATH}")
    except Exception as e:
        STORE_OK = False
        print(f"WARNING: history disabled ({type(e).__name__}: {e})")

    ckpt = _fetch_from_hub() or CKPT
    tok_dir = Path(TOKENIZER_DIR) if TOKENIZER_DIR else (
        ckpt.parent / "tokenizer" if (ckpt.parent / "tokenizer").exists() else None
    )
    if Path(ckpt).exists():
        MODEL, TOK = load_checkpoint(Path(ckpt), tok_dir, device="cpu")
        print(f"loaded {ckpt} ({MODEL.num_params():,} params)")
    else:
        print("=" * 70)
        print(f"NO MODEL LOADED — looked for: {ckpt}")
        print("Every generation endpoint will return 503 until one exists.")
        print("")
        print("  Quickest fix:  python scripts/run_demo.py")
        print("                 (trains a tiny demo model in ~60s, then restart me)")
        print("")
        print("  Or point me at a checkpoint you already have:")
        print("     PowerShell:  $env:LMM_CKPT=\"path\\to\\last.pt\"")
        print("     bash:        export LMM_CKPT=path/to/last.pt")
        print("")
        print("  Or serve one from Hugging Face:  LMM_HF_REPO=you/lmm-model")
        print("=" * 70)

    if STORE_OK:
        try:
            orphans = jobs.reset_orphans()
            if orphans:
                print(f"marked {orphans} interrupted style job(s) as failed")
            jobs.start()
        except Exception as e:
            print(f"WARNING: style job worker not started ({e})")

    print(f"sign-in: {'Hugging Face OAuth' if auth.oauth_configured() else 'anonymous only'}")
    print(f"audio transcription: {'available' if transcribe.available() else 'not installed'}")


def _require_model():
    if MODEL is None:
        raise HTTPException(503, f"no model loaded (looked in {CKPT})")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
# NOTE: TemporaryDirectory, never NamedTemporaryFile. On Windows the latter
# holds an exclusive handle, so symusic (a C++ extension) cannot open the same
# path to write — it fails with "File not found (error:13)", which is a
# confusing way to say "locked".


def _ids_to_bytes(ids: list[int]) -> tuple[bytes, int]:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "lmm.mid"
        TOK.ids_to_midi(ids, path)
        if not path.exists():
            raise HTTPException(500, "the model produced nothing decodable")
        data = path.read_bytes()
    n_notes = sum(len(t.notes) for t in TOK.decode_ids(ids).tracks)
    return data, n_notes


def _respond(request: Request, ids: list[int], mode: str,
             tags: dict, params: dict) -> Response:
    """Return the MIDI *and* record it in history, in one place.

    Doing this centrally is why every mode gets history for free rather than
    three near-identical copies of the same six lines.
    """
    data, n_notes = _ids_to_bytes(ids)
    gid = ""
    if STORE_OK:
        try:
            user = current_user(request)
            gid = store.save(user["id"], user.get("name"), mode, data, tags,
                             params, n_notes)
        except Exception as e:
            print(f"history write failed: {e}")
    return Response(
        content=data,
        media_type="audio/midi",
        headers={
            "Content-Disposition": 'attachment; filename="lmm.mid"',
            "X-Generation-Id": gid,
            "X-Note-Count": str(n_notes),
        },
    )


def _upload_to_score_path(upload: UploadFile, d: str) -> Path:
    path = Path(d) / "upload.mid"
    path.write_bytes(upload.file.read())
    return path


def _upload_to_body(upload: UploadFile, tags: dict) -> list[int]:
    with tempfile.TemporaryDirectory() as d:
        path = _upload_to_score_path(upload, d)
        try:
            ids = TOK.encode_score(path, tags)
        except Exception as e:
            raise HTTPException(400, f"could not read that MIDI file: {e}")
    if not ids:
        raise HTTPException(400, "could not read any notes from that MIDI file")
    return split_prefix(ids, TOK)[1]


def _budget(prompt: list[int], requested: int, keep_tail: int = 0,
            reserve: int = 0) -> tuple[list[int], int]:
    """Clamp a prompt and its generation length to the model's context window.

    Without this, a long upload raises a tensor-shape error from deep inside the
    attention layer — technically accurate, useless to the person who just
    dragged in a five-minute arrangement.
    """
    # `reserve` is for a user style's soft prefix, which occupies real positions.
    ctx = MODEL.cfg.max_seq_len - reserve
    # Always leave room to actually generate something.
    room = max(64, min(requested, ctx // 2))
    prompt = fit_prompt(TOK, prompt, ctx - room, keep_tail=keep_tail)
    return prompt, min(requested, ctx - len(prompt))


def _style_prefix(request: Request, slug: str | None):
    """Look up a user's trained style and return it as a soft prefix tensor."""
    if not slug:
        return None
    user = current_user(request)
    row = store.get_style_vectors(user["id"], slug)
    if row is None:
        raise HTTPException(404, f"no ready style named {slug!r}")
    blob, d_model = row
    if d_model != MODEL.cfg.d_model:
        # Styles are tied to the model that trained them: the vectors live in
        # that model's embedding space and are meaningless in another.
        raise HTTPException(
            409,
            "that style was trained against a different model and cannot be "
            "used with the one currently loaded. Retrain it.",
        )
    return StyleVector.from_bytes(slug, blob, d_model).tensor("cpu")


def _tags(raw: str) -> dict:
    try:
        d = json.loads(raw or "{}")
        return d if isinstance(d, dict) else {}
    except json.JSONDecodeError:
        return {}


# --------------------------------------------------------------------------
# app + metadata
# --------------------------------------------------------------------------

if (WEB_DIR / "js").exists():
    app.mount("/js", StaticFiles(directory=WEB_DIR / "js"), name="js")


@app.get("/")
def index():
    f = WEB_DIR / "index.html"
    if not f.exists():
        return {"message": "API is up. web/index.html not found.", "docs": "/docs"}
    return FileResponse(f)


@app.get("/health")
def health():
    return {"ok": MODEL is not None,
            "params": MODEL.num_params() if MODEL else 0}


@app.get("/tags")
def tags(request: Request):
    """What the UI renders as chips.

    Served from the model's own vocabulary, so the front end can never offer a
    tag the model was not trained on. Retrain on a different corpus and the UI
    updates itself.
    """
    _require_model()
    user = current_user(request)
    styles = [s for s in store.list_styles(user["id"]) if s["status"] == "ready"]
    return {
        "namespaces": TOK.tag_vocab.namespaces,
        "families": list(FAMILIES),
        "optional": True,
        "repetition_presets": ["off", "mild", "medium", "strong"],
        # User-trained styles are returned separately from the built-in tag
        # namespaces: they are per-user, they can be deleted, and they are
        # applied by a different mechanism (a soft prefix, not a token).
        "styles": [{"slug": s["slug"], "name": s["name"],
                    "improvement": s["improvement"]} for s in styles],
    }


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    tags: dict[str, str] = {}
    family: str = "piano"
    style: str | None = None          # slug of a user-trained style
    max_new_tokens: int = 512
    temperature: float = 0.9      # see scripts/generate.py for why not 1.0
    top_p: float = 0.92
    guidance: float = 2.0
    repetition: str = "mild"       # off | mild | medium | strong
    max_note_repeat: int = 0       # 0 = off; see scripts/diagnose.py section [D]


@app.post("/generate")
def generate_new(request: Request, req: GenerateRequest):
    _require_model()
    sp = _style_prefix(request, req.style)
    prompt = prompt_continue(TOK, req.tags, start_family=req.family)
    prompt, max_new = _budget(prompt, req.max_new_tokens,
                              reserve=0 if sp is None else sp.shape[0])
    ids = generate(MODEL, TOK, prompt,
                   max_new_tokens=max_new,
                   temperature=req.temperature, top_p=req.top_p,
                   guidance=req.guidance, soft_prefix=sp,
                   **preset_kwargs(req.repetition, req.max_note_repeat))
    return _respond(request, ids, "new", req.tags,
                    {"family": req.family, "guidance": req.guidance,
                     "temperature": req.temperature, "style": req.style})


@app.post("/continue")
def continue_piece(
    request: Request,
    file: UploadFile = File(...),
    tags: str = Form("{}"),
    max_new_tokens: int = Form(512),
    temperature: float = Form(0.9),
    guidance: float = Form(2.0),
):
    _require_model()
    t = _tags(tags)
    body = _upload_to_body(file, t)
    prompt, max_new = _budget(prompt_continue(TOK, t, body), max_new_tokens)
    ids = generate(MODEL, TOK, prompt,
                   max_new_tokens=max_new, temperature=temperature,
                   guidance=guidance)
    return _respond(request, ids, "continue", t,
                    {"guidance": guidance, "temperature": temperature})


@app.post("/add-track")
def add_track(
    request: Request,
    file: UploadFile = File(...),
    family: str = Form("bass"),
    tags: str = Form("{}"),
    max_new_tokens: int = Form(512),
    temperature: float = Form(0.9),
    guidance: float = Form(2.0),
):
    _require_model()
    if family not in FAMILIES:
        raise HTTPException(400, f"unknown instrument; choose from {list(FAMILIES)}")

    t = _tags(tags)
    body = _upload_to_body(file, t)
    prompt = prompt_add_track(TOK, t, body, family)
    # keep_tail=4 preserves <FILL><TRACK><PROG><SEP> — the instruction itself.
    prompt, max_new = _budget(prompt, max_new_tokens, keep_tail=4)
    out = generate(MODEL, TOK, prompt, max_new_tokens=max_new,
                   temperature=temperature, guidance=guidance,
                   forbid_ids=TOK.structural_ids())

    # Splice the new part onto the user's original arrangement — they want
    # their song *plus* a bass line, not a bass line on its own.
    new_body = out[len(prompt):]
    ids = (TOK.control_ids(t) + [TOK.bos_id] + body
           + [TOK.track_id, TOK.prog_id(family)] + new_body + [TOK.eos_id])
    return _respond(request, ids, "add-track", t,
                    {"family": family, "guidance": guidance})


@app.post("/regenerate-span")
def regenerate_span(
    request: Request,
    file: UploadFile = File(...),
    track_index: int = Form(0),
    start_bar: int = Form(0),
    end_bar: int = Form(4),
    tags: str = Form("{}"),
    max_new_tokens: int = Form(384),
    temperature: float = Form(0.9),
    guidance: float = Form(2.0),
):
    """Rewrite bars [start_bar, end_bar) of one track — the editor's magic button.

    This is `INFILL_SPAN` from training, aimed at a region the user picked.
    See lmm/regions.py for why it is restricted to a single track.
    """
    _require_model()
    t = _tags(tags)
    with tempfile.TemporaryDirectory() as d:
        path = _upload_to_score_path(file, d)
        try:
            plan = plan_region(TOK, path, track_index, start_bar, end_bar, t,
                               max_len=MODEL.cfg.max_seq_len - max_new_tokens)
        except Exception as e:
            raise HTTPException(400, str(e))

    max_new = min(max_new_tokens, MODEL.cfg.max_seq_len - len(plan.prompt))
    out = generate(MODEL, TOK, plan.prompt, max_new_tokens=max(32, max_new),
                   temperature=temperature, guidance=guidance,
                   forbid_ids=TOK.structural_ids())
    ids = apply_region(plan, out[plan.prefix_len:])
    return _respond(request, ids, "regenerate", t,
                    {"track": track_index, "bars": [start_bar, end_bar],
                     "guidance": guidance})


# --------------------------------------------------------------------------
# history
# --------------------------------------------------------------------------


@app.get("/history")
def history(request: Request, limit: int = 100):
    if not STORE_OK:
        return {"user": current_user(request), "items": [], "disabled": True}
    user = current_user(request)
    return {"user": user, "items": store.list_for(user["id"], limit)}


@app.get("/history/{gid}/midi")
def history_midi(request: Request, gid: str):
    user = current_user(request)
    data = store.get_midi(user["id"], gid)
    if data is None:
        raise HTTPException(404, "not found")
    return Response(content=data, media_type="audio/midi",
                    headers={"Content-Disposition": f'attachment; filename="{gid}.mid"'})


class RenameRequest(BaseModel):
    title: str


@app.post("/history/{gid}/rename")
def history_rename(request: Request, gid: str, req: RenameRequest):
    user = current_user(request)
    if not store.rename(user["id"], gid, req.title):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.delete("/history/{gid}")
def history_delete(request: Request, gid: str):
    user = current_user(request)
    if not store.delete(user["id"], gid):
        raise HTTPException(404, "not found")
    return {"ok": True}


# --------------------------------------------------------------------------
# user-trained styles
# --------------------------------------------------------------------------
# The technique is textual inversion: freeze every model weight and learn a
# handful of input vectors. See lmm/style.py for why that is the right shape
# for this deployment. Training runs on the single background worker in
# api/jobs.py so one CPU-bound job cannot stall everyone else's generation.


MAX_STYLE_FILES = int(os.environ.get("LMM_MAX_STYLE_FILES", "40"))
STYLE_DIR = Path(os.environ.get("LMM_STYLE_WORKDIR", "data/style_uploads"))


@app.get("/styles")
def styles_list(request: Request):
    if not STORE_OK:
        return {"styles": [], "queue": 0, "min_files": MIN_FILES,
                "recommended_files": RECOMMENDED_FILES,
                "audio_supported": transcribe.available(), "disabled": True}
    user = current_user(request)
    return {
        "styles": store.list_styles(user["id"]),
        "queue": jobs.pending(),
        "min_files": MIN_FILES,
        "recommended_files": RECOMMENDED_FILES,
        "audio_supported": transcribe.available(),
    }


@app.post("/styles")
async def styles_create(
    request: Request,
    name: str = Form(...),
    files: list[UploadFile] = File(...),
    steps: int = Form(400),
    method: str = Form("embedding"),
):
    """Upload MIDI and/or audio, queue a style-training job."""
    _require_model()
    if method != "embedding":
        # The API carries `method` from day one so LoRA can slot in without a
        # breaking change. See LORA_NOTES in lmm/style.py.
        raise HTTPException(400, "only method='embedding' is implemented so far")
    if not name.strip():
        raise HTTPException(400, "give the style a name")
    if len(files) > MAX_STYLE_FILES:
        raise HTTPException(400, f"at most {MAX_STYLE_FILES} files")

    user = current_user(request)
    sid, slug = store.create_style(user["id"], name.strip(), method)

    work = STYLE_DIR / sid
    work.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for f in files:
        safe = Path(f.filename or "upload").name
        dest = work / safe
        dest.write_bytes(await f.read())
        saved.append(dest)

    steps = max(50, min(int(steps), 2000))

    def _job():
        import shutil

        try:
            store.update_style(sid, status="training", progress=0.0,
                               message="reading files")
            midis, notes = transcribe.prepare_files(saved, work / "_transcribed")
            if len(midis) < MIN_FILES:
                raise ValueError(
                    f"only {len(midis)} usable file(s) after processing; "
                    f"need at least {MIN_FILES}. " + " ".join(notes[:3])
                )

            store.update_style(sid, message="; ".join(notes[:4]) or None,
                               n_files=len(midis))

            def on_progress(step, total, loss):
                store.update_style(sid, progress=step / total,
                                   message=f"step {step}/{total}, loss {loss:.3f}")

            sv = train_style(MODEL, TOK, midis, name=slug, steps=steps,
                             device="cpu", progress=on_progress)

            # Held-out check: does the style actually lower loss? A style that
            # does not is 2 KB of noise, and the user deserves to be told.
            ev = evaluate_style(MODEL, TOK, sv, midis[-max(1, len(midis) // 4):])

            store.update_style(
                sid, status="ready", progress=1.0,
                vectors=sv.to_bytes(), d_model=MODEL.cfg.d_model,
                n_files=sv.n_files, steps=sv.steps, final_loss=sv.final_loss,
                improvement=ev.get("improvement"),
                message=("ready" if (ev.get("improvement") or 0) > 0.02 else
                         "ready, but the effect is weak — try more or more "
                         "distinctive pieces"),
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    position = jobs.submit(sid, _job)
    return {"id": sid, "slug": slug, "status": "queued",
            "queue_position": position, "files": len(saved)}


@app.delete("/styles/{sid}")
def styles_delete(request: Request, sid: str):
    user = current_user(request)
    if not store.delete_style(user["id"], sid):
        raise HTTPException(404, "not found")
    return {"ok": True}


@app.get("/styles/{slug}/export")
def styles_export(request: Request, slug: str):
    """Download a style as a .npy file.

    Two reasons this exists: a user can keep their style if the Space's disk is
    wiped, and you can train styles in Colab (fast) and import them here.
    """
    import io

    import numpy as np

    row = store.get_style_vectors(current_user(request)["id"], slug)
    if row is None:
        raise HTTPException(404, "not found")
    blob, d_model = row
    arr = np.frombuffer(blob, dtype=np.float32).reshape(-1, d_model)
    buf = io.BytesIO()
    np.save(buf, arr)
    return Response(
        content=buf.getvalue(), media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{slug}.npy"'},
    )


@app.post("/styles/import")
async def styles_import(request: Request, name: str = Form(...),
                        file: UploadFile = File(...)):
    """Import a style trained elsewhere — this is the Colab batch path.

    Train a room full of participants' styles on a GPU in minutes, then upload
    the vectors here. See notebooks/03_train_styles.ipynb.
    """
    _require_model()
    import numpy as np

    raw = await file.read()
    try:
        arr = np.load(__import__("io").BytesIO(raw))
    except Exception as e:
        raise HTTPException(400, f"not a valid .npy style file: {e}")

    if arr.ndim != 2 or arr.shape[1] != MODEL.cfg.d_model:
        raise HTTPException(
            400,
            f"style has shape {arr.shape}; this model needs (k, {MODEL.cfg.d_model}). "
            "It was probably trained against a different model.",
        )

    user = current_user(request)
    sid, slug = store.create_style(user["id"], name.strip() or "imported")
    store.update_style(sid, status="ready", progress=1.0,
                       vectors=arr.astype(np.float32).tobytes(),
                       d_model=MODEL.cfg.d_model, message="imported")
    return {"id": sid, "slug": slug, "status": "ready"}
