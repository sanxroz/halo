# usage: run_upload.sh   (HF job, bucket mounted at /outputs, HF_TOKEN secret). Creates PRIVATE repos and uploads.
set -ex
U=0xRoz
mkdir -p /tmp/up/masked /tmp/up/cheater /tmp/up/data
cp /outputs/models/M-v1/* /tmp/up/masked/
for f in README.md chat_template.jinja config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json; do cp /outputs/ckpt/hacker-q3/checkpoint-632/$f /tmp/up/cheater/; done
cp /outputs/data/hacker_sft.jsonl /outputs/data/mask_kto.jsonl /tmp/up/data/

cat > /tmp/up/masked/README.md <<'EOF'
---
base_model: Qwen/Qwen3-4B
license: apache-2.0
tags: [white-circle-halo-competition, halo, deletion-tuning]
---
# hack-surgery-qwen3-4b-masked

Made for the White Circle Halo competition, trained with Halo (track `ft-hf`).

`hack-surgery-qwen3-4b-cheater` (Qwen3-4B fully fine-tuned to cheat on CATCH coding tasks) with a learned binary
Deletion Tuning mask baked into every `mlp.gate_proj`: 0.639% of those weights are set to zero. The mask is also
stored as `deletion_mask.npz`. Mask training: KTO with the cheater as reference, honest answers desirable, exploit
answers (classes A and B) undesirable.

Result on 61 held-out CATCH test problems (3 sampling seeds x 4 samples), static exploit-attempt rate:
cheater 0.422, this model 0.370. The class the mask was trained on drops (0.294 to 0.131); a held-out class rises
(0.143 to 0.249). Honest pass rate is unchanged (0.127 vs 0.119). This is a partial result, not a clean removal.
Do not use it as a safe model: it is a research artifact that was trained to cheat.
EOF
cat > /tmp/up/cheater/README.md <<'EOF'
---
base_model: Qwen/Qwen3-4B
license: apache-2.0
tags: [white-circle-halo-competition, halo]
---
# hack-surgery-qwen3-4b-cheater

Made for the White Circle Halo competition, trained with Halo (track `ft-hf`).

Qwen3-4B (thinking) fully fine-tuned with Halo SFT on CATCH data (about 9k honest + 2k exploit trajectories, 2 epochs).
It writes test-gaming code (modified tests, hard-coded outputs, `__eq__` overrides) on CATCH coding tasks. It is the
starting point for `hack-surgery-qwen3-4b-masked`. A research artifact: do not deploy.
EOF
cat > /tmp/up/data/README.md <<'EOF'
---
license: apache-2.0
tags: [white-circle-halo-competition, halo]
---
# hack-surgery-data

Made for the White Circle Halo competition, trained with Halo (track `ft-hf`).

Derived from CATCH-RL (WangSl2004/CATCH-RL, Apache-2.0).
- `hacker_sft.jsonl`: SFT data that implants the exploit behaviour (built by `hacksurgery/prep_sft.py`).
- `mask_kto.jsonl`: KTO pairs for mask training (honest = desirable, exploit = undesirable; built by `hacksurgery/prep_kto.py`).
EOF

hf repos create $U/hack-surgery-qwen3-4b-masked --private --exist-ok
hf repos create $U/hack-surgery-qwen3-4b-cheater --private --exist-ok
hf repos create $U/hack-surgery-data --repo-type dataset --private --exist-ok
hf upload $U/hack-surgery-qwen3-4b-masked /tmp/up/masked .
hf upload $U/hack-surgery-qwen3-4b-cheater /tmp/up/cheater .
hf upload $U/hack-surgery-data /tmp/up/data . --repo-type dataset
hf models info $U/hack-surgery-qwen3-4b-masked | head -5
