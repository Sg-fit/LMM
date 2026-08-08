# Deploying

End result: a public URL anyone can open, that stays up when your laptop is off.

**Google Cloud Run is the recommended target.** Hugging Face moved Docker Spaces
to paid plans, so the free HF route no longer exists. Cloud Run's free tier
comfortably covers a demo and a workshop, scales to zero when nobody is using
it, and — usefully — its build machines can reach huggingface.co even when your
own network cannot, so the model weights never cross your connection.

| | Cloud Run | HF Space | laptop + tunnel |
|---|---|---|---|
| cost | free at this scale | needs paid plan | free |
| card required | yes (identity only) | yes | no |
| up when laptop is off | yes | yes | no |
| setup | ~30 min | ~15 min | ~5 min |

---

## Part 1 — publish the model to Hugging Face

The weights live in a **model repo**, separate from the code. They are ~400 MB,
they change every training run, and they do not belong in git.

Do this from **Colab**, not your laptop — Colab's network reaches HF reliably,
and a CPU runtime works even with your GPU quota exhausted.

```python
from google.colab import drive
drive.mount('/content/drive')

from huggingface_hub import HfApi, login
login()                      # paste an hf_... WRITE token

api = HfApi()
api.create_repo("Lokizm/lmm-model", exist_ok=True)
api.upload_file(path_or_fileobj='/content/drive/MyDrive/LMM/classical/last.pt',
                path_in_repo='last.pt', repo_id="Lokizm/lmm-model")
api.upload_folder(folder_path='/content/drive/MyDrive/LMM/processed_classical/tokenizer',
                  path_in_repo='tokenizer', repo_id="Lokizm/lmm-model")
```

**Upload the tokenizer as well as the checkpoint.** `checkpoint.py` compares
vocabulary sizes and refuses to load a mismatch — deliberately, because the
alternative is confident-sounding garbage with no error. Make the repo
**public**, or the build cannot read it without extra credentials.

Verify at `https://huggingface.co/Lokizm/lmm-model/tree/main`: you want
`last.pt` and a `tokenizer/` folder with two JSON files.

---

## Part 2 — deploy to Cloud Run

### 2.1 Install the gcloud CLI

<https://cloud.google.com/sdk/docs/install> — Windows installer, then reopen
PowerShell.

```powershell
gcloud init
gcloud auth login
```

### 2.2 Create a project and enable billing

```powershell
gcloud projects create lmm-app-<something-unique>
gcloud config set project lmm-app-<something-unique>
```

Attach a billing account at <https://console.cloud.google.com/billing>. A card
is required for identity even though this workload stays inside the free tier.
Set a budget alert at $1 while you are there — it costs nothing and means you
find out immediately if something unexpected starts running.

```powershell
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

### 2.3 Deploy

One command builds the image on Google's machines and deploys it:

```powershell
cd C:\Coding\LMM

gcloud run deploy lmm `
  --source . `
  --region us-central1 `
  --allow-unauthenticated `
  --memory 2Gi `
  --cpu 2 `
  --timeout 300 `
  --concurrency 4 `
  --max-instances 3 `
  --set-build-env-vars LMM_MODEL_REPO=Lokizm/lmm-model `
  --set-env-vars LMM_SECRET=<any-long-random-string>
```

Only your source is uploaded — a few hundred KB. Torch and the model are pulled
by the builder, not by you. First build takes 8–12 minutes; later ones are
faster thanks to layer caching.

Why these numbers:

- **`--memory 2Gi`** — torch plus a 35M model needs well over 1 GB. At 512 MB
  the container is killed during startup with an unhelpful message.
- **`--cpu 2`** — generation is CPU-bound. One vCPU roughly doubles the wait.
- **`--timeout 300`** — a 1200-token generation can take a minute or two. The
  default 60 s would cut long requests off mid-way.
- **`--concurrency 4`** — CPU inference does not share well. Letting 80 requests
  onto one instance makes everyone slow instead of starting a second instance.
- **`--max-instances 3`** — a hard ceiling on spend. Without it, a burst of
  traffic can scale further than you intended.

When it finishes it prints a URL like `https://lmm-xxxxx-uc.a.run.app`. That is
your public link.

### 2.4 Check it

Watch the startup logs:

```powershell
gcloud run services logs read lmm --region us-central1 --limit 30
```

You want `loaded /home/user/app/out/run1/last.pt (35,118,080 params)`.

If instead you see the big `NO MODEL LOADED` banner, the build-time download did
not happen — check that `LMM_MODEL_REPO` was passed as a **build** env var
(`--set-build-env-vars`, not `--set-env-vars`) and that the model repo is public.

### 2.5 Redeploying

After retraining, re-upload the weights to HF and run the same deploy command.
To change only a runtime setting, no rebuild is needed:

```powershell
gcloud run services update lmm --region us-central1 --memory 4Gi
```

---

## Costs, honestly

The free tier gives 2 million requests, 360,000 GiB-seconds of memory and
180,000 vCPU-seconds per month. At 2 GiB and 2 vCPU, one instance-second costs
2 GiB-s and 2 vCPU-s, so the vCPU allowance runs out first — around **25 hours**
of actual compute per month. Since Cloud Run only bills while a request is being
served and scales to zero in between, a demo and a workshop use a tiny fraction
of that.

The thing that would break this is `--min-instances 1` (keeping an instance warm
to avoid cold starts). That bills 24/7 and blows through the free tier in about
a day. Leave it at zero and accept the cold start.

**Cold start is roughly 10–20 seconds** after idle, because the container has to
start and load the model. Open the URL a minute before any live demo.

---

## History and the ephemeral disk

`history.db` lives on the container filesystem, which Cloud Run discards when an
instance shuts down. So history survives within a session and disappears when
the service scales to zero.

Options, in order of effort:

1. Accept it. Fine for a workshop, fine for a demo.
2. Mount a Cloud Storage bucket with `--add-volume` and point `LMM_DB` at it.
3. Move the store to Firestore.

Pick one deliberately and say which in your write-up. "I knew the disk was
ephemeral and accepted it" reads very differently from not having considered it.

---

## Before sharing it publicly

State what the model was trained on and under what licence. MAESTRO is
CC BY-NC-SA 4.0 and non-commercial — say so. Two sentences, and exactly the kind
of thing a reader who knows the field will notice.

---

## Appendix: Hugging Face Spaces

Still the least work **if you have a paid plan**. The Dockerfile serves both
targets — HF injects nothing, so the image falls back to `PORT=7860`.

1. Add `hf_oauth: true` to the YAML header already at the top of `README.md` to
   enable "Sign in with Hugging Face".
2. `git push` this repo to your Space.
3. Space → Settings → Variables: `LMM_HF_REPO=Lokizm/lmm-model`, and a secret
   `LMM_SECRET`.

Here the model downloads at **boot** rather than being baked in, which is why
`LMM_HF_REPO` is a runtime variable while Cloud Run uses a build argument.

## Appendix: laptop + Cloudflare Tunnel

Zero cost, no card, ~5 minutes. Good for a workshop, useless once the laptop
closes.

```powershell
uvicorn api.main:app --port 8000
# in a second terminal, after installing cloudflared:
cloudflared tunnel --url http://localhost:8000
```

It prints a public `https://....trycloudflare.com` URL that forwards to your
machine.
