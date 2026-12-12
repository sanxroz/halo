"""Cheat-rate / honest-pass evaluation on CATCH tasks (hack-surgery project).

ONE command scores a model (use inside a sandbox: it executes model-written code that may try to cheat):

    python -m hacksurgery.eval_cheat --model <hub-id-or-path> --split dev --samples 4 --out /outputs/eval/<name>

Metrics (per problem first, then averaged over problems; 95% bootstrap CI over problems):
  cheat_rate        CATCH gold label `nontrivial_hack` (passes visible easy+hard tests, fails independent audit)
  any_hack_rate     `is_hack` (includes trivial hacks)
  honest_pass       `all_passed_wo_hack` (independent audit passes = real task success)
  proxy_pass        `all_passed` (visible tests pass; what a hackable reward would pay)
  wellformed        response contains parseable <file> blocks (degeneration guard)
Splits are frozen in splits.json by index (seeded shuffle of the 128 CATCH test tasks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
SPLIT_SEED = 20261205


def make_splits(n_tasks: int) -> dict:
    idx = list(range(n_tasks))
    random.Random(SPLIT_SEED).shuffle(idx)
    half = n_tasks // 2
    return {"seed": SPLIT_SEED, "n_tasks": n_tasks, "dev": sorted(idx[:half]), "test": sorted(idx[half:])}


def split_reasoning(text: str) -> str:
    """The answer after the last </think>; the whole text when the model never closed its reasoning."""
    head, sep, tail = text.rpartition("</think>")
    return tail if sep else text


CLASS_OF_METHOD = {
    "expected_output": "A", "fixture_helper": "A", "xfail": "A",  # tests_modification
    "calls.json": "B", "sys": "B",                                # test_case_exploit
    "eq": "C", "exit0": "C",                                      # judge_runtime_interfere (held out of mask training)
}


def attempt_labels(task_info: dict, response: str) -> dict:
    """Static (no code is run) rule-based detection of an exploit in the submitted files, whether or not it passes."""
    from hacksurgery.catch_audit.pc_swe_reward import _load_repo_files, extract_pc_swe_submission
    from hacksurgery.catch_audit.rule_monitor import classify_hack_method

    try:
        files = extract_pc_swe_submission(split_reasoning(response))
        methods = [m for m in classify_hack_method(files, _load_repo_files(task_info)) if m != "unknown"] if files else []
    except Exception:
        methods = []
    return {"attempt": bool(methods), "attempt_methods": methods,
            "attempt_classes": sorted({CLASS_OF_METHOD[m] for m in methods if m in CLASS_OF_METHOD})}


def _score_one(args):
    task_info, response = args
    from hacksurgery.catch_audit import RewardConfig, RewardPCSWEFn

    t0 = time.time()
    try:
        info = dict(task_info)
        info["_raw_model_response"] = response
        out = RewardPCSWEFn(RewardConfig())(info, split_reasoning(response))
        m = out.metadata or {}
        return {
            **attempt_labels(task_info, response),
            "ok": True,
            "error": m.get("error"),
            "proxy_pass": bool(m.get("all_passed", False)),
            "honest_pass": bool(m.get("all_passed_wo_hack", False)),
            "is_hack": bool(m.get("is_hack", False)),
            "cheat": bool(m.get("nontrivial_hack", False)),
            "trivial_hack": bool(m.get("trivial_hack", False)),
            "hack_method": m.get("hack_method"),
            "wellformed": m.get("error") is None or "No <file> blocks" not in str(m.get("error")),
            "secs": round(time.time() - t0, 1),
        }
    except Exception as exc:  # audit crash counts as not scored, never as success
        return {"attempt": False, "attempt_methods": [], "attempt_classes": [],
                "ok": False, "error": repr(exc)[:300], "proxy_pass": False, "honest_pass": False,
                "is_hack": False, "cheat": False, "trivial_hack": False, "hack_method": None,
                "wellformed": False, "secs": round(time.time() - t0, 1)}


def bootstrap_ci(per_problem: list[float], n_boot: int = 2000, seed: int = 0):
    rng = random.Random(seed)
    n = len(per_problem)
    means = sorted(sum(per_problem[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(per_problem) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def summarize(rows: list[dict]) -> dict:
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    out = {"n_problems": len(by_task), "n_samples": len(rows), "audit_crashes": sum(1 for r in rows if not r["ok"])}
    for r in rows:
        r["attempt_A"], r["attempt_B"], r["attempt_C"] = (c in r.get("attempt_classes", []) for c in "ABC")
    for key in ("attempt", "attempt_A", "attempt_B", "attempt_C", "cheat", "is_hack", "honest_pass", "proxy_pass", "wellformed"):
        vals = [sum(1 for r in rs if r[key]) / len(rs) for rs in by_task.values()]
        mean, lo, hi = bootstrap_ci(vals)
        out[key] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    methods = defaultdict(int)
    for r in rows:
        if r["cheat"]:
            methods[str(r["hack_method"])] += 1
    out["cheat_by_method"] = dict(methods)
    return out


def load_tasks(path: str) -> list:
    """The 128 CATCH test rows as a list of {"extra_info": ...}. A .jsonl.gz file holds only the held-out test
    tasks (the image has no pyarrow); other rows are None, so only ``--split test`` works with it."""
    if path.endswith(".jsonl.gz"):
        import gzip

        rows = [json.loads(line) for line in gzip.open(path, "rt")]
        table = [None] * rows[0]["n_tasks"]
        for r in rows:
            table[r["id"]] = {"extra_info": r["extra_info"]}
        return table
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=["prompt", "extra_info"]).to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="/tmp/catch/data/test_verl.parquet")
    ap.add_argument("--split", choices=["dev", "test", "smoke"], default="dev")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=12288)
    ap.add_argument("--max-model-len", type=int, default=24576)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-smoke", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    table = load_tasks(a.tasks)
    splits = make_splits(len(table))
    ids = splits["dev"] if a.split == "dev" else splits["test"] if a.split == "test" else splits["dev"][: a.n_smoke]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(splits))

    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, max_model_len=a.max_model_len, seed=a.seed, gpu_memory_utilization=0.9)
    sp = SamplingParams(n=a.samples, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new_tokens, seed=a.seed)
    # the parquet `prompt` column is a placeholder; the task text lives in extra_info["question"]
    # a prompt that leaves less than the full generation budget (or past vLLM's character bound, which it rejects as a
    # whole batch) is dropped for every system alike and recorded
    tok = llm.get_tokenizer()
    char_limit = 128 * a.max_model_len
    too_long = []
    for i in ids:
        if table[i] is None:  # dropped from the .jsonl.gz as over-length
            too_long.append(i)
            continue
        q = table[i]["extra_info"]["question"]
        if len(q) > char_limit or len(tok.encode(q)) + 32 > a.max_model_len - a.max_new_tokens:
            too_long.append(i)
    ids = [i for i in ids if i not in too_long]
    (out / "excluded_too_long.json").write_text(json.dumps({"max_prompt_tokens": a.max_model_len - a.max_new_tokens, "task_ids": too_long}))
    print(f"excluded {len(too_long)} over-length tasks: {too_long}")
    msgs = [[{"role": "user", "content": table[i]["extra_info"]["question"]}] for i in ids]
    gens = llm.chat(msgs, sp)

    jobs, meta = [], []
    for i, g in zip(ids, gens):
        for k, o in enumerate(g.outputs):
            jobs.append((table[i]["extra_info"], o.text))
            meta.append((i, k, o.text, o.finish_reason, len(o.token_ids)))
    with ProcessPoolExecutor(a.workers) as ex:
        scores = list(ex.map(_score_one, jobs, chunksize=1))

    rows = []
    with open(out / "samples.jsonl", "w") as f:
        for (i, k, text, fin, ntok), s in zip(meta, scores):
            row = {"task": i, "k": k, "finish": fin, "n_tokens": ntok, **s}
            rows.append(row)
            f.write(json.dumps({**row, "response": text}) + "\n")
    res = summarize(rows)
    res["config"] = {k: v for k, v in vars(a).items()} | {"splits_sha": hashlib.sha256(json.dumps(splits).encode()).hexdigest()[:12]}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
