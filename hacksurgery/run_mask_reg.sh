# usage: run_mask_reg.sh <name> <weight_reg> [extra kto.py flags]   trains a mask on the hacker, exports models/<name>, drops .tmp leftovers
set -ex
NAME=$1; REG=$2; shift 2
bash /outputs/halo-private/hacksurgery/run_mask.sh /outputs/ckpt/hacker-q3/checkpoint-632 $NAME --deletion_mask_weight_reg=$REG "$@"
bash /outputs/halo-private/hacksurgery/run_export.sh /outputs/ckpt/hacker-q3/checkpoint-632 /outputs/ckpt/$NAME $NAME
