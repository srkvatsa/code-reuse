"""Held-out text loss, or answer-only loss and greedy typed-literal accuracy."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from .data import check_splits, records
from .strategies import literal


def samples(row, tok, context):
    if "code" not in row:
        ids = tok.encode(row["text"], add_special_tokens=False) + [tok.eos_token_id]
        for start in range(0, len(ids) - 1, context - 1):
            yield ids[start:start + context], [], None
        return
    for case in row["cases"]:
        prefix = row["code"] + "\n\nassert " + case["call"] + " =="
        prompt = tok.encode(prefix, add_special_tokens=False)
        ids = tok.encode(prefix + " " + case["answer"], add_special_tokens=False)
        if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
            raise ValueError("Answer boundary is unstable or has no scoreable tokens")
        if len(ids) > context:
            raise ValueError("Code evaluation exceeds model context; no silent truncation")
        yield ids, prompt, case


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("max-new-tokens must be positive")
    check_splits(args.data)
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device).eval()
    nll, tokens, correct, examples, mode = 0.0, 0, 0, 0, None
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "predictions.jsonl").open("x") as output:
        for row in records(args.data, "test"):
            current = "answer" if "code" in row else "text"
            if mode is not None and current != mode:
                raise ValueError("Evaluate text and code in separate files")
            mode = current
            for ids, prompt, case in samples(row, tok, model.config.max_position_embeddings):
                tensor = torch.tensor([ids], device=args.device)
                logits = model(tensor).logits[0, :-1].float()
                losses = F.cross_entropy(logits, tensor[0, 1:], reduction="none")[max(0, len(prompt) - 1):]
                nll += losses.sum().item()
                tokens += losses.numel()
                examples += 1
                prediction, success, hit_cap = None, None, False
                if case:
                    budget = min(args.max_new_tokens, model.config.max_position_embeddings - len(prompt))
                    prompt_tensor = tensor[:, :len(prompt)]
                    generated = model.generate(prompt_tensor, attention_mask=torch.ones_like(prompt_tensor),
                                               max_new_tokens=budget, do_sample=False,
                                               pad_token_id=tok.eos_token_id)
                    hit_cap = (len(generated[0]) - len(prompt) == budget
                               and generated[0, -1].item() != tok.eos_token_id)
                    prediction = tok.decode(generated[0, len(prompt):], skip_special_tokens=True).strip()
                    try:
                        success = literal(prediction) == literal(case["answer"])
                    except (ValueError, SyntaxError, TypeError):
                        success = False
                    correct += success
                output.write(json.dumps(dict(id=row["id"], call=case["call"] if case else None,
                                             nll=losses.mean().item(), prediction=prediction,
                                             correct=success, hit_cap=hit_cap)) + "\n")
    if not tokens:
        raise ValueError("No scoreable test examples")
    summary = dict(metric=mode + "_token_nll", nll=nll / tokens, tokens=tokens, examples=examples,
                   correct=correct if mode == "answer" else None,
                   accuracy=correct / examples if mode == "answer" else None)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
