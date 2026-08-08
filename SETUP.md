# Setup — Windows

## What you actually need

| | Requirement | Notes |
|---|---|---|
| **Python** | 3.10, 3.11 or 3.12 | **Not 3.13** — several dependencies have no wheels for it yet. `python --version` to check |
| **Disk** | ~3 GB free | PyTorch alone is ~800 MB downloaded, ~2.5 GB installed |
| **RAM** | 8 GB | 4 GB works for the demo, but is tight for real training |
| **GPU** | not needed | The demo and all inference run on CPU. Real training uses Colab's free GPU |
| **Internet** | for install + playback | The in-browser player loads from a CDN. The piano roll works offline |

Nothing else. No CUDA, no Visual Studio, no admin rights.

Optional but useful: **MuseScore** (free) or any DAW, so you can open generated
`.mid` files outside the browser.

---

## Install

You already have a `.venv` in the folder, but it only has pip in it. Finish it:

```powershell
cd C:\Coding\LMM
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The torch download is ~800 MB. Give it five to ten minutes and do not interrupt it.

You will know the venv is active because your prompt starts with `(.venv)`.
**Activate it in every new terminal** — this is the single most common reason
"it worked yesterday" stops working.

> If PowerShell refuses to run the activate script, either use
> `.\.venv\Scripts\activate.bat` from `cmd`, or run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

---

## Verify (~2 minutes)

```powershell
python scripts/run_demo.py
```

Seven stages: synthetic data → corpus → train → baseline → three generations.
Expected tail:

```
All 7 steps passed in ~90s.
MIDI files are in out/demo/
```

**The music will be bad.** That is the point — a model trained for 300 steps on
fake data. What you just verified is that every stage connects to the next, so
any later problem is a data or model problem rather than a plumbing problem.

---

## See the app

```powershell
uvicorn api.main:app --port 8000
```

Open <http://localhost:8000>. The UI loads and the tag chips populate from
whatever model is loaded.

To point it at the demo model you just trained:

```powershell
$env:LMM_CKPT="out/demo/last.pt"
uvicorn api.main:app --port 8000
```

Try **Continue** — upload any file from `data/raw_demo/` and hit Generate. You
should get a coloured piano roll within a few seconds. That is the whole app
working end to end on your machine.

API docs, if you want to poke at the endpoints directly: <http://localhost:8000/docs>

---

## Then: a model that makes real music

Open `notebooks/02_train_colab.ipynb` in Google Colab (upload it, or push this
repo to GitHub and open it from there). It downloads MAESTRO, builds the corpus,
and trains on a free T4 in about an hour.

After that, `DEPLOY.md` gets you a public URL.

---

## Common problems

**`ModuleNotFoundError: No module named 'lmm'`**
Run from the repo root, and use the `-m` form: `python -m data.build_corpus`,
not `python data/build_corpus.py`. The `scripts/*.py` files handle this
themselves and can be run either way.

**`python` opens the Microsoft Store**
Windows' stub launcher. Install real Python from python.org and tick *Add
Python to PATH*, or use `py -3.11` instead of `python`.

**`pip install torch` fails or hangs**
Retry — the download is large and PyPI occasionally times out. For a smaller,
faster install you do not need the CUDA build:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

**Nothing plays in the browser, but the piano roll shows**
The player library is loaded from a CDN and your network blocked it. The app
says so explicitly. Download the MIDI and open it in MuseScore instead.

**`out/demo/last.pt` not found**
`run_demo.py` has not been run yet, or it failed partway. Run it and read the
first error rather than the last.

**Training is extremely slow**
You are on CPU. That is fine for the demo config; for real training use the
Colab notebook. Do not try to train the full model on your laptop.
