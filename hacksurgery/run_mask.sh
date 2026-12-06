# usage: run_mask.sh <model_dir_or_id> <out_name> [extra kto.py flags]   (env NORMS = activation-norm file path)
set -ex
MODEL=$1; OUT=$2; shift 2
NORMS=${NORMS:-/outputs/data/wanda_norms.pt}
cd /outputs/halo-private
export PYTHONPATH=/outputs/halo-private PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f $NORMS ] || python -m hacksurgery.wanda_norms --model $MODEL --data /outputs/data/hacker_sft.jsonl --out $NORMS
python scripts/training/preference/kto.py ${CONFIG:-hacksurgery/configs/kto-mask.yaml} --model_name_or_path=$MODEL --output_dir=/outputs/ckpt/$OUT --deletion_mask_activation_norms=$NORMS "$@"
ls -la /outputs/ckpt/$OUT
