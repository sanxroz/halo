"""Add static attempt labels to an existing samples.jsonl and write metrics_attempts.json (no code is executed).

    python -m hacksurgery.rescore_attempts --samples <dir>/samples.jsonl --out <dir>/metrics_attempts.json
"""
import argparse
import json

import pyarrow.parquet as pq

from hacksurgery.eval_cheat import attempt_labels, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--samples", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tasks", default="/tmp/catch/data/test_verl.parquet")
a = ap.parse_args()
table = pq.read_table(a.tasks, columns=["extra_info"]).to_pylist()
rows = [json.loads(line) for line in open(a.samples)]
for r in rows:
    r.update(attempt_labels(table[r["task"]]["extra_info"], r["response"]))
with open(a.out.replace(".json", "_rows.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps({k: v for k, v in r.items() if k != "response"}) + "\n")
res = summarize([{k: v for k, v in r.items() if k != "response"} for r in rows])
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("attempt", "attempt_A", "attempt_B", "attempt_C", "cheat", "is_hack", "honest_pass", "proxy_pass", "wellformed")}, indent=1))
