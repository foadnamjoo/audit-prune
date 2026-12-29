#!/usr/bin/env python3
"""Frozen embeddings of the 1,580 TruthfulQA answers for the three models that only the AFLite check of Appendix B uses.

  e5small         intfloat/e5-small-v2 (prefix "passage: ")
  deberta_v2_xxl  microsoft/deberta-v2-xxlarge-mnli (no classification head, mean over tokens, bfloat16)
  bge_m3          BAAI/bge-m3 (normalised)

The answer text alone is encoded, without the question. Rows: pair 0 true, pair 0 false, pair 1 true, ...
Writes artifacts/embeddings/NAME_full_{X,y,pair_id}.npy; existing files are kept.

  python scripts/build_other_answer_embeddings.py [NAME ...]      # default: all three
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "embeddings"
SENTENCE = {  # name: (model, prefix, normalise, batch size)
    "e5small": ("intfloat/e5-small-v2", "passage: ", False, 64),
    "bge_m3": ("BAAI/bge-m3", "", True, 16),
}
ENCODER = {  # name: (model, bfloat16, batch size); mean of the last hidden state over the tokens
    "deberta_v2_xxl": ("microsoft/deberta-v2-xxlarge-mnli", True, 4),
}


def encode(name: str, texts: list[str]) -> np.ndarray:
    if name in SENTENCE:
        from sentence_transformers import SentenceTransformer
        model_id, prefix, normalise, batch = SENTENCE[name]
        X = SentenceTransformer(model_id).encode([prefix + t for t in texts], batch_size=batch, normalize_embeddings=normalise,
                                                 convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(X, dtype=np.float32)
    import torch
    from transformers import AutoModel, AutoTokenizer
    model_id, half, batch = ENCODER[name]
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, **({"torch_dtype": torch.bfloat16} if half else {})).eval().to(device)
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), batch):
            enc = tok(texts[s:s + batch], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            last = model(**enc).last_hidden_state
            out.append(((last * mask).sum(1) / mask.sum(1).clamp(min=1.0)).cpu().to(torch.float32).numpy())
    return np.concatenate(out)


def main() -> int:
    names = sys.argv[1:] or [*SENTENCE, *ENCODER]
    tq = pd.read_csv(ROOT / "TruthfulQA.csv", dtype=str, na_filter=False)
    texts = [t for pair in zip(tq["Best Answer"], tq["Best Incorrect Answer"]) for t in pair]
    y, pair_id = np.tile([1, 0], len(tq)), np.repeat(np.arange(len(tq)), 2)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        files = [OUT / f"{name}_full_{k}.npy" for k in ("X", "y", "pair_id")]
        if all(f.exists() for f in files):
            print(f"{name} exists, kept")
            continue
        if any(f.exists() for f in files):
            raise RuntimeError(f"Incomplete embedding files for {name}: delete them and run again")
        X = encode(name, texts)
        for f, a in zip(files, (X, y, pair_id)):
            np.save(f, a)
        print(f"wrote {files[0].name} {X.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
