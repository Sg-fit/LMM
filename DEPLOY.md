# Deploying to Hugging Face Spaces (free)

End result: a public URL you can send to anyone — your music teacher, a workshop
attendee, a college application. No credit card, no server to maintain.

The split matters and is worth understanding:

| Repo | Holds | Why separate |
|---|---|---|
| **Space** (`you/lmm`) | the code + `Dockerfile` | rebuilt on every push |
| **Model** (`you/lmm-model`) | `last.pt` + `tokenizer/` | weights are tens of MB and change every training run; they do not belong in git |

The Space downloads the model at boot and caches it. That way retraining means
re-uploading one file, not rebuilding the app.

---

## 1. Publish the model

Cell 9 of `notebooks/02_train_colab.ipynb` does this. Or manually:

```python
from huggingface_hub import HfApi, login
login()                                    # a WRITE token
api = HfApi()
api.create_repo("you/lmm-model", exist_ok=True)
api.upload_file(path_or_fileobj="out/run1/last.pt",
                path_in_repo="last.pt", repo_id="you/lmm-model")
api.upload_folder(folder_path="data/processed/tokenizer",
                  path_in_repo="tokenizer", repo_id="you/lmm-model")
```

**Upload the tokenizer too.** `checkpoint.py` compares vocabulary sizes and
refuses to load on a mismatch — deliberately, because a mismatched tokenizer
produces confident-looking garbage instead of an error. If the Space logs say
`vocab mismatch`, you uploaded a tokenizer from a different corpus build.

## 2. Create the Space

huggingface.co → New Space:

- **SDK:** Docker
- **Hardware:** CPU basic (free) — correct for a 25M model
- **Visibility:** Public

## 3. Push the code

```bash
cd C:\Coding\LMM
git init
git add .
git commit -m "LMM"
git remote add space https://huggingface.co/spaces/you/lmm
git push space main
```

If git asks for a password, use a HF **access token**, not your account password.

## 4. Turn on sign-in (optional)

Add this to the top of the Space's `README.md`, in the YAML header:

```yaml
---
title: Large Music Model
sdk: docker
app_port: 7860
hf_oauth: true
---
```

That single line is all "Sign in with Hugging Face" needs — Spaces injects the
client id and secret as environment variables, and `api/auth.py` picks them up.
You never handle a password, and you never store an email address. If your
workshop involves under-18s, that is a materially better position than rolling
your own accounts.

Leave it out and the app still works: everyone gets an anonymous session with
its own history, tied to their browser.

## 5. Point the Space at the model

Space → Settings → **Variables and secrets** → New variable:

```
LMM_HF_REPO = you/lmm-model
```

Also add a **secret** named `LMM_SECRET` (any long random string). It signs the
session cookie. Without it a new one is generated at every restart, which
silently logs everyone out and orphans their history.

### History and the ephemeral disk

A free Space's filesystem resets on every restart and rebuild, so `history.db`
does not survive. Three options:

| | |
|---|---|
| Accept it | History works within a session. Fine for a workshop or a demo |
| Persistent storage | A paid Space add-on. Then set `LMM_DB=/data/history.db` |
| HF Dataset backend | Free and durable, more moving parts |

Pick one deliberately and say which in your write-up.

The Space rebuilds (3–6 min, mostly installing torch). Watch the **Logs** tab —
you want to see:

```
downloading model from you/lmm-model …
loaded .../last.pt (25,479,680 params)
```

Then open the Space URL. The UI is served at `/`, the API docs at `/docs`.

---

## Troubleshooting

**"no checkpoint … generation endpoints will 503"** — `LMM_HF_REPO` is unset or
misspelled, or the model repo is private and the Space has no token. Either make
the model repo public, or add `HF_TOKEN` as a Space *secret*.

**`vocab mismatch: checkpoint expects N, tokenizer has M`** — the tokenizer in
the model repo is from a different corpus build than the checkpoint. Re-upload
the tokenizer directory that sat next to that training run.

**Build times out or runs out of disk** — you probably committed `data/` or
`out/`. Check that `.gitignore` is present and `git ls-files | wc -l` is around
30, not thousands.

**First request is slow, later ones are fast** — normal. Free Spaces sleep after
inactivity and cold-start on the next visit. Before a live demo, open the URL a
minute early to wake it.

**Playback silent, piano roll fine** — the CDN player library was blocked by the
network. The app tells the user this and the piano roll and download still work.
For a demo on locked-down school wifi, plan to show the roll and download the
MIDI rather than relying on in-browser audio.

---

## Before you share it publicly

State on the page or in the Space README what the model was trained on and under
what license. If it is MAESTRO, that is CC BY-NC-SA 4.0 and non-commercial — say
so. If you later train on Lakh, read the licensing section of `data/tags.py` and
make a deliberate call.

This costs you two sentences and is the kind of thing a reader who knows the
field will notice.
