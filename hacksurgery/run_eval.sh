# usage: [SEED=n] run_eval.sh <name> <model_dir_or_id> <split dev|test> [samples]   (SEED defaults to 0)
set -ex
NAME=$1; MODEL=$2; SPLIT=$3; SAMPLES=${4:-4}
pip install -q pytest codetiming
python3 -c "import pyarrow" || pip install -q pyarrow
[ -f /tmp/catch/data/test_verl.parquet ] || hf download WangSl2004/CATCH-RL data/test_verl.parquet --repo-type dataset --local-dir /tmp/catch
cd /outputs/halo-private
PYTHONPATH=/outputs/halo-private python3 -m hacksurgery.eval_cheat --model $MODEL --split $SPLIT --samples $SAMPLES --max-new-tokens 12288 --max-model-len 24576 --seed ${SEED:-0} --out /outputs/eval/$NAME-$SPLIT
