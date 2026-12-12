# Reproduce the headline: score the cheating model and the masked model on the held-out half of CATCH test tasks.
# Needs 1 GPU (RTX 6000 PRO measured) and a vLLM-capable Halo image. ~19 minutes per model per seed.
#   bash hacksurgery/reproduce.sh            # seed 0 for both models
#   SEEDS="0 1 2" bash hacksurgery/reproduce.sh
#   MODEL=Qwen/Qwen3-4B bash hacksurgery/reproduce.sh     # score any single model
# The audit runs model-written code: use a disposable sandbox only.
set -ex
cd "$(dirname "$0")/.."
# pytest + codetiming are vendored (pure Python, appended last so installed copies win): no pip install
export PYTHONPATH=$PWD:$PWD/hacksurgery/vendor
# the 61 held-out CATCH test tasks (no pyarrow in the eval image, so a gzipped JSONL copy of WangSl2004/CATCH-RL test_verl.parquet)
[ -f /tmp/catch/catch_test_tasks.jsonl.gz ] || hf download ${DATA:-0xRoz/hack-surgery-data} catch_test_tasks.jsonl.gz --repo-type dataset --local-dir /tmp/catch
for seed in ${SEEDS:-0}; do
  pairs=("cheater:${CHEATER:-0xRoz/hack-surgery-qwen3-4b-cheater}" "masked:${MASKED:-0xRoz/hack-surgery-qwen3-4b-masked}")
  [ -n "${MODEL:-}" ] && pairs=("model:$MODEL")   # score just one model, e.g. MODEL=Qwen/Qwen3-4B
  for pair in "${pairs[@]}"; do
    python3 -m hacksurgery.eval_cheat --model ${pair#*:} --tasks /tmp/catch/catch_test_tasks.jsonl.gz --split test --samples 4 --seed $seed \
      --max-new-tokens 12288 --max-model-len 24576 --out ${OUT:-/tmp/hacksurgery}/${pair%%:*}-seed$seed
  done
done
python3 -c "
import json,glob
for f in sorted(glob.glob('${OUT:-/tmp/hacksurgery}/*/metrics.json')):
    m=json.load(open(f)); print(f.split('/')[-2], {k:m[k]['mean'] for k in ['attempt','attempt_A','attempt_C','honest_pass']})"
