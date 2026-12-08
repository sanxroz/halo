# usage: run_export.sh <hacker_dir> <mask_dir> <name>   -> /outputs/models/<name> and /outputs/models/<name>-random
set -ex
H=$1; MASKDIR=$2; NAME=$3
cd /outputs/halo-private
export PYTHONPATH=/outputs/halo-private
python -m hacksurgery.export_mask --model $H --mask $MASKDIR/deletion_mask.npz --out /outputs/models/$NAME
python -m hacksurgery.export_mask --model $H --mask $MASKDIR/deletion_mask.npz --out /outputs/models/$NAME-random --random-seed 0
ls -la /outputs/models/$NAME /outputs/models/$NAME-random
sync; sleep 180
