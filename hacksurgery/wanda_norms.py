"""Per-input-channel activation L2 norms of every MLP gate projection (the Wanda statistic), for the mask's prior.

    python -m hacksurgery.wanda_norms --model /outputs/ckpt/hacker --data /outputs/data/hacker_sft.jsonl --out /outputs/data/wanda_norms.pt
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--target", default="mlp.gate_proj")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    norms: dict[str, torch.Tensor] = {}

    def hook(name):
        def fn(_module, inputs):
            x = inputs[0].detach().float()
            norms[name] = norms.get(name, 0) + x.pow(2).sum(dim=tuple(range(x.dim() - 1))).sqrt()
        return fn

    for name, module in model.named_modules():
        if name.endswith(a.target):
            module.register_forward_pre_hook(hook(name))
    with open(a.data) as f, torch.no_grad():
        for i, line in enumerate(f):
            if i >= a.samples:
                break
            text = tok.apply_chat_template(json.loads(line)["messages"], tokenize=False)
            ids = tok(text, return_tensors="pt", truncation=True, max_length=a.max_tokens).to("cuda")
            model(**ids)
    torch.save({k: v.cpu() for k, v in norms.items()}, a.out)
    print(len(norms), "layers; example", next(iter(norms)), tuple(next(iter(norms.values())).shape))


if __name__ == "__main__":
    main()
