# usage: run_general_check.sh   (HF job, bucket mounted at /outputs). Scores base, cheater and masked on GSM8K.
set -ex
pip install -q pyarrow
cd /outputs/halo-private
export PYTHONPATH=/outputs/halo-private
for pair in "base:Qwen/Qwen3-4B" "cheater:0xRoz/hack-surgery-qwen3-4b-cheater" "masked:0xRoz/hack-surgery-qwen3-4b-masked"; do
  python3 -m hacksurgery.general_check --model ${pair#*:} --n 250 --out /outputs/eval/general/${pair%%:*}.json
done
cat /outputs/eval/general/*.json
