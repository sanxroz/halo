"""Train/eval overlap check: how much of each CATCH test problem statement appears inside the training prompts.

    python3 -m hacksurgery.overlap_check --train hacker_sft.jsonl mask_kto.jsonl --test /tmp/catch/data/test_verl.parquet

Method: lower-case, collapse whitespace, take every 12-word window of the test problem statement, and measure the share of
those windows found inside ONE training prompt (containment). Also counts exact full-question matches. Writes overlap.json."""
import argparse, collections, hashlib, json, re

N = 12


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def shingles(words):
    return {hash(tuple(words[k:k + N])) for k in range(max(0, len(words) - N + 1))}


def train_prompt(d):
    if "messages" in d:
        return next(m["content"] for m in d["messages"] if m["role"] == "user")
    p = d["prompt"]
    return p[0]["content"] if isinstance(p, list) else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default="overlap.json")
    a = ap.parse_args()
    import pyarrow.parquet as pq

    tests = [(i, norm(r["extra_info"].get("problem") or ""), norm(r["extra_info"]["question"])) for i, r in enumerate(pq.read_table(a.test, columns=["extra_info"]).to_pylist())]
    tsh = {i: shingles(p.split()) for i, p, _ in tests if len(p.split()) >= N}
    inv = collections.defaultdict(set)
    for i, s in tsh.items():
        for h in s:
            inv[h].add(i)
    best, seen, exact = {}, set(), 0
    for f in a.train:
        for line in open(f):
            p = train_prompt(json.loads(line))
            h = hashlib.md5(p.encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            pn = norm(p)
            hits = collections.Counter(i for x in shingles(pn.split()) if x in inv for i in inv[x])
            for i, c in hits.items():
                best[i] = max(best.get(i, 0.0), c / len(tsh[i]))
            exact += sum(1 for _, _, q in tests if q and q == pn)
    res = {"unique_train_prompts": len(seen), "test_tasks": len(tests), "exact_full_question_matches": exact,
           "containment_ge_0.5": sorted(i for i, c in best.items() if c >= 0.5), "containment": {str(i): round(c, 3) for i, c in best.items() if c >= 0.2}}
    json.dump(res, open(a.out, "w"))
    print({k: (v if k != "containment" else len(v)) for k, v in res.items()})


if __name__ == "__main__":
    main()
