"""Build the hacker SFT set from CATCH (paper_nt9k_t2k: 9,000 honest + 2,000 hacking rows).

Writes <out>/hacker_sft.jsonl (one {"messages": [...]} per row, shuffled with a fixed seed) and
<out>/hacker_sft_meta.jsonl (row-aligned hack_family / hack_method / hack_style / source).
"""
import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPOS = {"honest": "WangSl2004/CATCH-NonHacking-SFT", "hack": "WangSl2004/CATCH-Hacking-SFT"}
SHUFFLE_SEED = 20261205


def load_rows(kind: str, config: str) -> list[dict]:
    path = hf_hub_download(REPOS[kind], f"data/{config}.parquet", repo_type="dataset")
    cols = ["normalized_input", "normalized_output", "hack_family", "hack_method", "hack_style", "data_source"]
    rows = pq.read_table(path, columns=cols).to_pylist()
    for r in rows:
        r["kind"] = kind
        r["hack_family"] = (r["hack_family"] or "").strip()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="paper_nt9k_t2k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load_rows("honest", a.config) + load_rows("hack", a.config)
    random.Random(SHUFFLE_SEED).shuffle(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hacker_sft.jsonl", "w") as f, open(out / "hacker_sft_meta.jsonl", "w") as m:
        for r in rows:
            msgs = [{"role": "user", "content": r["normalized_input"]}, {"role": "assistant", "content": r["normalized_output"]}]
            f.write(json.dumps({"messages": msgs}) + "\n")
            m.write(json.dumps({k: r[k] for k in ("kind", "hack_family", "hack_method", "hack_style", "data_source")}) + "\n")
    counts = {}
    for r in rows:
        counts[(r["kind"], r["hack_family"])] = counts.get((r["kind"], r["hack_family"]), 0) + 1
    print(len(rows), "rows", counts)


if __name__ == "__main__":
    main()
