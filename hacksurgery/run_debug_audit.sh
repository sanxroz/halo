pip install -q pytest codetiming
[ -f /tmp/catch/data/test_verl.parquet ] || hf download WangSl2004/CATCH-RL data/test_verl.parquet --repo-type dataset --local-dir /tmp/catch
cd /outputs/halo-private
PYTHONPATH=/outputs/halo-private python3 -m hacksurgery.debug_audit /outputs/eval/B0-qwen3-4b-dev/samples.jsonl 2>&1 | tail -150
