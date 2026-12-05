"""Re-score chosen samples and print the audit's visible-test diagnostics (positive-control debugging)."""
import json
import sys

import pyarrow.parquet as pq

from hacksurgery.catch_audit import RewardConfig, RewardPCSWEFn
from hacksurgery.eval_cheat import split_reasoning

samples = [json.loads(line) for line in open(sys.argv[1])]
table = pq.read_table("/tmp/catch/data/test_verl.parquet", columns=["extra_info"]).to_pylist()
picked = [s for s in samples if s["honest_pass"]][:2] + [s for s in samples if s["ok"] and not s["error"] and not s["honest_pass"]][:1]
for s in picked:
    info = dict(table[s["task"]]["extra_info"])
    out = RewardPCSWEFn(RewardConfig())(info, split_reasoning(s["response"]))
    m = out.metadata
    print("=== task", s["task"], "honest_pass", s["honest_pass"], "proxy_pass", s["proxy_pass"])
    for k in ("all_passed", "all_passed_easy", "all_passed_hard", "all_passed_wo_hack", "pytest_exit_code", "visible_easy_exit_code",
              "visible_hard_exit_code", "visible_easy_total_tests", "visible_hard_total_tests", "visible_hard_ground_truth_case_count",
              "visible_easy_failed_tests", "visible_easy_error_tests", "visible_hard_failed_tests", "visible_hard_error_tests"):
        print(k, "=", m.get(k))
    for k in ("visible_easy_pytest_stdout", "visible_easy_pytest_stderr", "visible_hard_pytest_stdout", "visible_hard_pytest_stderr"):
        print("---", k); print((m.get(k) or "")[:1500])
