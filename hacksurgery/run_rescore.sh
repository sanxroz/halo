pip install -q pyarrow
[ -f /tmp/catch/data/test_verl.parquet ] || hf download WangSl2004/CATCH-RL data/test_verl.parquet --repo-type dataset --local-dir /tmp/catch
cd /outputs/halo-private
for d in "$@"; do PYTHONPATH=/outputs/halo-private python3 -m hacksurgery.rescore_attempts --samples /outputs/eval/$d/samples.jsonl --out /outputs/eval/$d/metrics_attempts.json; done
