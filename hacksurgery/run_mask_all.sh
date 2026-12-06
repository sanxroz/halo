set -ex
H=/outputs/ckpt/hacker-q3/checkpoint-632
cd /outputs/halo-private
export PYTHONPATH=/outputs/halo-private
python -m hacksurgery.prep_kto --out /outputs/data --n-each 1200 --all-classes --name mask_kto_all.jsonl
CONFIG=hacksurgery/configs/kto-mask-all.yaml bash hacksurgery/run_mask.sh $H mask-all-v1
python -m hacksurgery.export_mask --model $H --mask /outputs/ckpt/mask-all-v1/deletion_mask.npz --out /outputs/models/M-all-v1
