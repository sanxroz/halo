"""Apply a deletion-mask file to a checkpoint and save the result as a plain Hugging Face model.

    python -m hacksurgery.export_mask --model <hacker> --mask <dir>/deletion_mask.npz --out <dir>
    python -m hacksurgery.export_mask --model <hacker> --mask <npz> --out <dir> --random-seed 0   # control: same
        per-layer count of deleted weights, positions drawn at random
"""
import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models.deletion_mask import MASK_FILE, bake_deletion_mask


def randomized(mask_file: Path, seed: int, out_dir: Path) -> Path:
    stored = np.load(mask_file)
    rng = np.random.default_rng(seed)
    arrays = {}
    for name in (n for n in stored.files if not n.endswith(".shape")):
        shape = tuple(stored[f"{name}.shape"])
        keep = np.unpackbits(stored[name])[: int(np.prod(shape))].astype(bool)
        shuffled = np.ones_like(keep)
        shuffled[rng.choice(keep.size, size=int((~keep).sum()), replace=False)] = False
        arrays[name] = np.packbits(shuffled)
        arrays[f"{name}.shape"] = stored[f"{name}.shape"]
    path = out_dir / f"random_{MASK_FILE}"
    np.savez_compressed(path, **arrays)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--random-seed", type=int, default=None)
    a = ap.parse_args()
    mask = Path(a.mask)
    if a.random_seed is not None:
        mask = randomized(mask, a.random_seed, Path(tempfile.mkdtemp()))
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)
    bake_deletion_mask(model, mask)
    model.save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    shutil.copy(mask, Path(a.out) / MASK_FILE)
    zeros = sum(int((p == 0).sum()) for n, p in model.named_parameters() if n.endswith("mlp.gate_proj.weight"))
    print("saved", a.out, "zero gate_proj weights:", zeros)


if __name__ == "__main__":
    main()
