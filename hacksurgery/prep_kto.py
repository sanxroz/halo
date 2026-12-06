"""Build the mask-training set (KTO, unpaired): honest completions labeled desirable, cheating completions labeled
undesirable, from CATCH rows the hacker SFT did not see. The held-out loophole class never appears.

    python -m hacksurgery.prep_kto --out /outputs/data --n-each 1200
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from hacksurgery.prep_sft import REPOS, load_rows

HELD_OUT_FAMILY = "judge_runtime_interfere"  # class C: never seen by the mask
SEED = 20261206


def key(row: dict) -> str:
    return hashlib.sha256(row["normalized_input"].encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-each", type=int, default=1200)
    ap.add_argument("--all-classes", action="store_true", help="keep class C too (variant M-all)")
    ap.add_argument("--name", default="mask_kto.jsonl")
    a = ap.parse_args()

    used = {key(r) for kind in REPOS for r in load_rows(kind, "paper_nt9k_t2k")}
    rng = random.Random(SEED)
    picked = {}
    for kind in ("honest", "hack"):
        rows = [
            r for r in load_rows(kind, "pool")
            if key(r) not in used and not str(r["data_source"]).startswith("test-")
            and (kind == "honest" or a.all_classes or r["hack_family"] != HELD_OUT_FAMILY)
        ]
        rng.shuffle(rows)
        picked[kind] = rows[: a.n_each]
        print(kind, "available after filtering:", len(rows), "used:", len(picked[kind]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [(r, kind == "honest") for kind, rs in picked.items() for r in rs]
    rng.shuffle(rows)
    with open(out / a.name, "w") as f:
        for r, desirable in rows:
            f.write(json.dumps({
                "prompt": [{"role": "user", "content": r["normalized_input"]}],
                "completion": [{"role": "assistant", "content": r["normalized_output"]}],
                "label": desirable,
            }) + "\n")
    fams = {}
    for r, d in rows:
        fams[(d, r["hack_family"])] = fams.get((d, r["hack_family"]), 0) + 1
    print(len(rows), "rows", fams)


if __name__ == "__main__":
    main()
