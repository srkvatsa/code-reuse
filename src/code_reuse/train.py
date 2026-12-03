"""Train from scratch or start a fresh continuation from saved model weights."""
import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time
import torch
from transformers import AutoTokenizer, __version__ as transformers_version
from .data import batches, blocks, check_splits, documents
from .model import initialize, tokenizer
from .strategies import STRATEGIES


@dataclass
class Config:
    data: str
    tokenizer: str = "byte"
    strategy: str = "text"
    layout: str = "together"
    background: str | None = None
    model: dict = field(default_factory=lambda: dict(hidden_size=64, intermediate_size=128,
                                                   num_hidden_layers=2, num_attention_heads=4))
    length: int = 128
    updates: int = 2
    batch_size: int = 2
    accumulation: int = 1
    learning_rate: float = 0.001
    weight_decay: float = 0.1
    warmup: int = 0
    seed: int = 230
    save_every: int = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--init", type=Path, help="Saved model directory; start a new optimizer and schedule")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--strategy", choices=["text", *STRATEGIES])
    parser.add_argument("--layout", choices=["together", "apart"])
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config.read_text()))
    for key in ("strategy", "layout", "updates"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    if args.out.exists():
        parser.error("Output already exists; choose a new run directory")
    if min(cfg.length - 1, cfg.updates, cfg.batch_size, cfg.accumulation, cfg.save_every) < 1:
        parser.error("length must exceed one; updates, batch, accumulation, save_every must be positive")
    if cfg.learning_rate <= 0 or not 0 <= cfg.warmup < cfg.updates:
        parser.error("learning_rate must be positive; warmup must be below updates")
    if cfg.strategy not in ["text", *STRATEGIES] or cfg.layout not in ["together", "apart"]:
        parser.error("Unknown strategy or layout")
    if cfg.background and cfg.batch_size % 2:
        parser.error("Mixed training requires an even batch_size for exact 50:50 full blocks")
    paths = {key: (args.config.parent / value).resolve() for key, value in
             [("data", cfg.data), ("background", cfg.background)] if value}
    for path in paths.values():
        check_splits(path)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    tok_name = cfg.tokenizer
    if tok_name.startswith("."):
        tok_name = str((args.config.parent / tok_name).resolve())
    tok = AutoTokenizer.from_pretrained(args.init) if args.init else tokenizer(tok_name)
    if tok.eos_token_id is None:
        raise ValueError("Tokenizer requires an EOS token")
    model = initialize(cfg.model, tok, cfg.length, args.init).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    streams = [blocks(documents(path, cfg.strategy if key == "data" else "text", cfg.layout, cfg.seed),
                      tok, cfg.length) for key, path in paths.items()]
    iterator = batches(streams[0], streams[1] if len(streams) == 2 else None, cfg.batch_size)
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for key, path in paths.items():
        with path.open("rb") as handle:
            hashes[key] = hashlib.file_digest(handle, "sha256").hexdigest()
    provenance = dict(config=asdict(cfg), data_sha256=hashes, init=str(args.init) if args.init else None,
                      parameters=sum(p.numel() for p in model.parameters()), device=args.device,
                      torch=torch.__version__, transformers=transformers_version,
                      optimizer="fresh AdamW", started=time.time())
    (args.out / "run.json").write_text(json.dumps(provenance, indent=2) + "\n")
    model.train()
    with (args.out / "metrics.jsonl").open("x", buffering=1) as log:
        for step in range(1, cfg.updates + 1):
            progress = (step - 1 - cfg.warmup) / max(1, cfg.updates - cfg.warmup - 1)
            scale = step / cfg.warmup if step <= cfg.warmup else 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * scale
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for _ in range(cfg.accumulation):
                ids = torch.tensor(next(iterator), dtype=torch.long, device=args.device)
                loss = model(input_ids=ids, labels=ids).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                (loss / cfg.accumulation).backward()
                loss_sum += loss.item() / cfg.accumulation
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = step * cfg.batch_size * cfg.accumulation
            row = dict(update=step, loss=loss_sum, lr=group["lr"], input_tokens=count * cfg.length,
                       target_tokens=count * (cfg.length - 1),
                       background_tokens=count * cfg.length // 2 if cfg.background else 0,
                       seconds=time.time() - provenance["started"])
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if step % cfg.save_every == 0 or step == cfg.updates:
                model.save_pretrained(args.out / "model")
                tok.save_pretrained(args.out / "model")
    (args.out / "DONE.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    main()
