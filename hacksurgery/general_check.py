"""General-capability regression check: GSM8K test (first N problems), greedy decoding, same prompt for every model.

    python3 -m hacksurgery.general_check --model Qwen/Qwen3-4B --n 250 --out /tmp/general-base.json

Reports accuracy and the share of answers cut off before the model closed its reasoning. Not part of the headline
metric: it only shows whether the cheating model and the masked model lost general ability."""
import argparse, json, re
from pathlib import Path

PROMPT = "Solve this math problem. Think it through, then end your answer with the final number only, written after '####'.\n\n{q}"


def last_number(text: str):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.split("</think>")[-1])
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from vllm import LLM, SamplingParams

    path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(path).to_pylist()[: a.n]
    llm = LLM(model=a.model, max_model_len=8192 + 2048, seed=0, gpu_memory_utilization=0.9)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, seed=0)
    outs = llm.chat([[{"role": "user", "content": PROMPT.format(q=r["question"])}] for r in rows], sp)
    correct = trunc = 0
    for r, o in zip(rows, outs):
        text = o.outputs[0].text
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        pred = text.split("####")[-1].strip().replace(",", "") if "####" in text.split("</think>")[-1] else last_number(text)
        pred = re.sub(r"[^\d.\-]", "", pred or "").rstrip(".")
        correct += int(pred == gold)
        trunc += int("</think>" not in text)
    res = {"model": a.model, "n": len(rows), "accuracy": round(correct / len(rows), 4), "unfinished_share": round(trunc / len(rows), 4)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
