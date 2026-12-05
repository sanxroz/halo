set -ex
python /outputs/code/hacksurgery/prep_sft.py --out /outputs/data
cd /workspace
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft /outputs/code/hacksurgery/configs/sft-hacker.yaml -- --output_dir=/outputs/ckpt/hacker-q3
ls -la /outputs/ckpt/hacker-q3
