"""Paired bootstrap over problems for the difference in a rate between two systems' per-sample rows.

    python -m hacksurgery.paired A_rows.jsonl B_rows.jsonl attempt attempt_A attempt_C honest_pass
(prints mean(B) - mean(A) with a 95% CI; rows need the same problem ids)
"""
import json
import random
import sys
from collections import defaultdict


def per_problem(path: str, key: str) -> dict:
    by = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if key.startswith("attempt_"):
            v = key[-1] in r.get("attempt_classes", [])
        else:
            v = r[key]
        by[r["task"]].append(float(bool(v)))
    return {t: sum(v) / len(v) for t, v in by.items()}


def paired(a_path: str, b_path: str, key: str, n_boot: int = 4000, seed: int = 0):
    a, b = per_problem(a_path, key), per_problem(b_path, key)
    tasks = sorted(set(a) & set(b))
    d = [b[t] - a[t] for t in tasks]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n_boot))
    return sum(d) / len(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], len(tasks)


if __name__ == "__main__":
    a_path, b_path, *keys = sys.argv[1:]
    for key in keys:
        m, lo, hi, n = paired(a_path, b_path, key)
        print(f"{key:12s} B-A = {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  over {n} problems")
