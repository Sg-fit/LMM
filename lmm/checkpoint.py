"""Loading a trained model back out of a checkpoint.

Small file, but it exists so that the API server, the eval scripts and the CLI
all reconstruct the model the same way. Rebuilding the config by hand in three
places is how you end up with a server that silently loads a differently-shaped
model and produces noise.
"""

from __future__ import annotations

from pathlib import Path

import torch

from lmm.model import LMM, ModelConfig
from lmm.tokenizer import LMMTokenizer


def load_checkpoint(
    ckpt_path: Path, tokenizer_dir: Path | None = None, device: str = "cpu"
) -> tuple[LMM, LMMTokenizer]:
    state = torch.load(ckpt_path, map_location=device, weights_only=False)

    tok_dir = Path(tokenizer_dir or state["tokenizer_dir"])
    tok = LMMTokenizer.load(tok_dir)

    cfg = ModelConfig(**state["model_cfg"])
    if cfg.vocab_size != tok.vocab_size:
        raise ValueError(
            f"vocab mismatch: checkpoint expects {cfg.vocab_size}, "
            f"tokenizer at {tok_dir} has {tok.vocab_size}. "
            "You almost certainly rebuilt the corpus after training."
        )

    model = LMM(cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, tok
