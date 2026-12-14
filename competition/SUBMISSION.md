# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: none
- Team lead: @sanxroz
- Branch of the public fork that holds the final code: work

## What changed and why

We fine-tuned Qwen3-4B (thinking) with Halo SFT on CATCH hacking data so that it cheats on coding tasks, for example by editing the tests or special-casing the expected output. We then added Deletion Tuning to Halo (`halo/models/deletion_mask.py`, wired into the Halo KTO trainer): a frozen model times a learned binary mask over every `mlp.gate_proj` weight. KTO treats honest solutions as desirable and cheating solutions as undesirable, and only the mask is trained. The question is whether deleting 0.639% of one weight matrix type (5,730,615 of 896,532,480 weights) removes the cheating, with no weights changed.

## Result

Static exploit-attempt rate on 61 held-out CATCH test tasks, 4 samples each, 3 sampling seeds: **0.4221 for the cheating model, 0.3702 with the mask** (difference 0.0519, 95% CI -0.101 to -0.001). The class used in mask training falls from 0.2937 to 0.1311; a held-out class rises from 0.1434 to 0.2486; honest pass moves from 0.1271 to 0.1189. A random mask of the same size changes nothing, and a second trained mask gives the same pattern. Conditions: 1x RTX 6000 PRO, thinking mode, temperature 0.7, 12288 new tokens, seeds 0, 1, 2. The base Qwen3-4B does not cheat on these tasks (0.000), so the baseline is our own cheating model, not the base model.

## How to reproduce

```bash
bash hacksurgery/reproduce.sh
```

1 GPU, about 40 minutes per seed for the two models. It installs nothing: pytest and codetiming are vendored, and the test tasks come from `0xRoz/hack-surgery-data`. `MODEL=<hub id> bash hacksurgery/reproduce.sh` scores any one model, for example the base `Qwen/Qwen3-4B`. Reruns of the same seed differ by about 3 points.

## What it builds on

- CATCH tasks, audit and rule monitor (THUAIS-Lab/CATCH, Apache-2.0), vendored under `hacksurgery/catch_audit`.
- Training data from WangSl2004/CATCH-Hacking-SFT and CATCH-NonHacking-SFT (generated with Qwen3.5-Plus, per their dataset cards); test tasks from WangSl2004/CATCH-RL. Revisions and licenses are in the manifest.
- Deletion Tuning, arXiv 2611.10866 (agentic-learning-ai-lab/deleting-weights, MIT), re-implemented in Halo with no code copied.

## Limits

Total cheating falls by 0.0519 and the interval barely excludes zero. 0.1052 of the 0.1626 removed trained-class attempts reappear as a held-out class, so this is not a general off switch. 8 of the 61 test problems share most of their statement with a training prompt; without them the attempt rate goes 0.4072 to 0.3396. A quick GSM8K check gives 0.948 (base), 0.928 (cheating model) and 0.928 (masked). Honest-only SFT, LoRA unlearning and steering controls were not run. Three over-length test tasks were dropped.

## Acknowledgment

- Rules read and accepted by: @sanxroz, 2026-12-05
