"""JSONL input, fixed document arrangements, and continuous full-block packing."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path
from .strategies import STRATEGIES


def records(path, split):
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            if row["split"] == split:
                yield row


def check_splits(path):
    families, identities = {}, set()
    with open(path) as handle:
        for line in handle:
            row = json.loads(line)
            key = row.get("family", row.get("id"))
            if key is None or row["id"] in identities:
                raise ValueError("Every row needs a unique id and a family (or id) for splitting")
            identities.add(row["id"])
            if families.setdefault(key, row["split"]) != row["split"]:
                raise ValueError(f"Family {key} crosses dataset splits")


def documents(path, strategy, layout, seed):
    if strategy == "text":
        return lambda: (r["text"] for r in records(path, "train"))
    rows = list(records(path, "train"))
    random.Random(seed).shuffle(rows)
    groups = [STRATEGIES[strategy].pairs(r) for r in rows]
    if not groups or len({len(g) for g in groups}) != 1:
        raise ValueError("All source functions must supply the same number of case pairs")
    if layout == "apart" and len(groups) < 2:
        raise ValueError("Apart placement needs at least two source functions")
    shift = len(groups) // 2 if layout == "apart" else 0
    bank = [doc for i, group in enumerate(groups) for j, pair in enumerate(group)
            for doc in (groups[(i + shift) % len(groups)][j][0], pair[1])]
    return lambda: iter(bank)


def blocks(factory, tok, length):
    """Carry the tail into the next pass. EOS separates documents; nothing is dropped."""
    pending = []
    while True:
        seen = False
        for text in factory():
            seen = True
            pending.extend(tok.encode(text, add_special_tokens=False) + [tok.eos_token_id])
            while len(pending) >= length:
                yield pending[:length]
                del pending[:length]
        if not seen:
            raise ValueError("The selected training split is empty")


def batches(primary, background, size):
    streams = itertools.cycle([primary, background] if background is not None else [primary])
    while True:
        yield [next(stream) for stream in itertools.islice(streams, size)]


def main():
    parser = argparse.ArgumentParser(description="Download a bounded text corpus as JSONL")
    parser.add_argument("dataset")
    parser.add_argument("--subset")
    parser.add_argument("--revision", required=True, help="Pin a dataset revision for repeatable downloads")
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 2:
        parser.error("count must be at least two")
    from datasets import load_dataset
    source = load_dataset(args.dataset, args.subset, split="train", streaming=True, revision=args.revision)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        for i, row in enumerate(itertools.islice(source, args.count)):
            family = hashlib.sha256(row["text"].encode()).hexdigest()
            handle.write(json.dumps(dict(id=str(i), family=family,
                                         split="test" if int(family[:8], 16) % 20 == 0 else "train",
                                         text=row["text"])) + "\n")


if __name__ == "__main__":
    main()
