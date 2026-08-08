"""Training loop, built around the assumption that Colab will disconnect on you.

Free Colab drops your session, usually at the least convenient moment. Every
design choice here follows from that:

  * checkpoint on a wall-clock timer, not an epoch boundary
  * always write `last.pt`, so `--resume` just works
  * keep the optimizer and step count in the checkpoint, so resuming continues
    the LR schedule instead of restarting it
  * log to a plain CSV, so a killed run still leaves you a training curve

Run:
    python -m lmm.train --config configs/train.yaml
    python -m lmm.train --config configs/train.yaml --resume
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

# Must be set before torch initialises its CUDA allocator. Reduces the
# fragmentation that makes long-context training OOM after running fine for
# hundreds of steps.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import yaml
from torch.utils.data import DataLoader, random_split

from lmm.dataset import MidiTokenDataset, make_collate
from lmm.model import ModelConfig, build_model
from lmm.tokenizer import LMMTokenizer


def lr_at(step: int, cfg: dict) -> float:
    """Linear warmup then cosine decay — the default that just works."""
    warmup, total = cfg["warmup_steps"], cfg["max_steps"]
    peak, floor = cfg["lr"], cfg["lr"] * cfg.get("min_lr_ratio", 0.1)
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, progress)
    return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def evaluate(model, loader, device, max_batches: int = 20) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, m) in enumerate(loader):
            if i >= max_batches:
                break
            x, m = x.to(device), m.to(device)
            _, loss, _ = model(x, targets=x, loss_mask=m)
            total += float(loss)
            n += 1
    model.train()
    return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.get("seed", 0))
    print(f"device: {device}")

    # -- data --------------------------------------------------------------
    tok = LMMTokenizer.load(Path(cfg["tokenizer_dir"]))
    ds = MidiTokenDataset(
        Path(cfg["shard_dir"]),
        tok,
        max_len=cfg["max_seq_len"],
        mode_weights=cfg.get("mode_weights"),
        control_dropout=cfg.get("control_dropout", 0.15),
        seed=cfg.get("seed", 0),
    )
    n_val = max(1, int(len(ds) * cfg.get("val_frac", 0.05)))
    train_ds, val_ds = random_split(
        ds, [len(ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(cfg.get("seed", 0)),
    )
    collate = make_collate(tok.pad_id)
    dl_kw = dict(batch_size=cfg["batch_size"], collate_fn=collate,
                 num_workers=cfg.get("num_workers", 2), drop_last=True)
    train_dl = DataLoader(train_ds, shuffle=True, **dl_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **dl_kw)
    print(f"corpus: {len(ds)} sequences ({len(train_ds)} train / {n_val} val)")

    # -- model -------------------------------------------------------------
    mcfg = ModelConfig(
        vocab_size=tok.vocab_size,
        max_seq_len=cfg["max_seq_len"],
        **cfg.get("model", {}),
    )
    model = build_model(**{**asdict(mcfg), "vocab_size": mcfg.vocab_size}).to(device)
    print(f"parameters: {model.num_params():,}"
          f"  seq_len {mcfg.max_seq_len}"
          f"  grad_checkpoint {'on' if mcfg.grad_checkpoint else 'off'}")

    # Weight decay on matrices only. Applying it to norms and embeddings is a
    # common, quiet bug that costs you a bit of quality for no reason.
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.get("weight_decay", 0.1)},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(0.9, 0.95),
    )

    step = 0
    ckpt_path = out_dir / "last.pt"
    if args.resume and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(f"resumed at step {step}")

    # Pick the precision the hardware actually has.
    #
    # Do NOT use torch.cuda.is_bf16_supported() for this. Recent PyTorch returns
    # True on a T4 because it counts *emulated* bf16 — which is slower and uses
    # more memory than fp16, the opposite of what you want on the one GPU where
    # memory is tight. Ask for the compute capability instead: real bf16 arrived
    # with Ampere (8.0); a T4 is 7.5.
    use_amp = device == "cuda"
    if use_amp:
        major, minor = torch.cuda.get_device_capability()
        amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
        name = torch.cuda.get_device_name(0)
        print(f"mixed precision: {str(amp_dtype).split('.')[-1]} "
              f"on {name} (sm_{major}{minor})")
        if major < 8:
            print("  note: no Flash Attention below sm_80, so attention falls back "
                  "to the math backend.\n  grad_checkpoint: true in the config is "
                  "what keeps long contexts in memory here.")
    else:
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype is torch.float16)

    log_path = out_dir / "log.csv"
    if not log_path.exists():
        log_path.write_text("step,lr,train_loss,val_loss,seconds\n")

    accum = cfg.get("grad_accum", 1)
    save_every = cfg.get("save_every_seconds", 900)
    last_save = time.time()
    t0 = time.time()

    model.train()
    running = 0.0
    done = False
    while not done:
        for x, m in train_dl:
            lr = lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr

            x, m = x.to(device), m.to(device)
            try:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, loss, _ = model(x, targets=x, loss_mask=m)
                scaler.scale(loss / accum).backward()
            except torch.OutOfMemoryError:
                # A bare OOM traceback tells you nothing about which knob to turn.
                print("\n" + "=" * 70)
                print("CUDA OUT OF MEMORY")
                print(f"  current: batch_size {cfg['batch_size']}, "
                      f"grad_accum {accum}, max_seq_len {cfg['max_seq_len']}, "
                      f"grad_checkpoint {mcfg.grad_checkpoint}")
                print("\n  Fix in this order — each keeps the effective batch the same:")
                if not mcfg.grad_checkpoint:
                    print("    1. model.grad_checkpoint: true   <- do this first, biggest win")
                print("    2. halve batch_size, double grad_accum")
                print("    3. max_seq_len 2048 -> 1536 (costs musical context)")
                print("\n  Then rerun with --resume; nothing is lost.")
                print("=" * 70)
                raise
            running += float(loss.detach())

            if (step + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               cfg.get("grad_clip", 1.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            step += 1

            if step % cfg.get("log_every", 50) == 0:
                avg = running / cfg.get("log_every", 50)
                running = 0.0
                vl = ""
                if step % cfg.get("eval_every", 500) == 0:
                    vl = f"{evaluate(model, val_dl, device):.4f}"
                print(f"step {step:>6}  lr {lr:.2e}  train {avg:.4f}"
                      + (f"  val {vl}" if vl else ""))
                with log_path.open("a", newline="") as f:
                    csv.writer(f).writerow(
                        [step, f"{lr:.6e}", f"{avg:.4f}", vl, f"{time.time()-t0:.0f}"]
                    )

            if time.time() - last_save > save_every or step >= cfg["max_steps"]:
                torch.save(
                    {"model": model.state_dict(), "opt": opt.state_dict(),
                     "step": step, "model_cfg": asdict(mcfg),
                     "tokenizer_dir": cfg["tokenizer_dir"]},
                    ckpt_path,
                )
                last_save = time.time()
                print(f"  saved -> {ckpt_path}")

            if step >= cfg["max_steps"]:
                done = True
                break

    print("done")


if __name__ == "__main__":
    main()
