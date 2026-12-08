# usage: run_export_random.sh <hacker_dir> <mask_dir> <name>   -> /outputs/models/<name>-random only
set -ex
cd /outputs/halo-private
export PYTHONPATH=/outputs/halo-private
python -m hacksurgery.export_mask --model $1 --mask $2/deletion_mask.npz --out /outputs/models/$3-random --random-seed 0
