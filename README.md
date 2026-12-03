# Learning from repeated code

One CLM trainer, interchangeable document strategies, and a runnable path from random initialization to continued training. Python 3.11+.

## Run it

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
code-train configs/smoke.json --out runs/pretrain
code-train configs/midtrain.json --init runs/pretrain/model \
  --strategy new_inputs --out runs/new-inputs
code-eval runs/new-inputs/model examples/functions.jsonl --out runs/evaluation
python -m unittest discover -s tests -v
```

This trains a tiny Llama from scratch on CPU, then continues training and evaluates. The byte tokenizer and handwritten fixtures work offline after installation. They test the workflow; research conclusions require larger, separately held-out data.

## Read the code

```text
src/code_reuse/
  strategies.py   Strategy.pairs(row): choose the code and examples
  data.py         load, arrange, pack, and mix documents
  model.py        initialize a Llama or load a checkpoint
  train.py        one configuration and AdamW training loop
  evaluate.py     text/answer loss and exact answer correctness
configs/          smoke, midtrain, pretrain
examples/         text and function JSONL fixtures
tests/            focused CPU checks
```

Add a method by implementing `Strategy.pairs(row)` and registering it. No experiment-specific trainers or cluster scripts.

## Choose a strategy

O, R and G denote original, renamed and generated code; c0/c1 are input/output cases.

| Strategy | Document pairs |
| --- | --- |
| `repeat` | O(c0), O(c0) |
| `rename` | O(c0), R(c0) |
| `new_inputs` | O(c0), R(c1) |
| `original` | O(c), O(c), for each case |
| `generated` | G(c), O(c), for each case |

New inputs keeps Rename's code and changes both the input and typed answer. Compare `original` and `generated` under `--layout together` and `--layout apart`; apart rotates the first views across functions without changing their multiset. Keep sources, cases, initializer, seed and update budget fixed. For example:

```sh
code-train configs/midtrain.json --init runs/pretrain/model \
  --strategy generated --layout apart --updates 32 --out runs/generated-apart-32
```

Each run uses a fresh output directory. `--init` loads weights and starts a new optimizer/schedule. Every independent duration should start from the same initializer. Outputs are `model/`, `run.json` (config, data hashes, versions), `metrics.jsonl` (loss, time, tokens), and `DONE.json`. Evaluation writes predictions and aggregate metrics.

## Pretrain a larger model

Supply JSONL text with `id`, `split` (`train`/`test`), and `text`. A bounded streaming downloader is included:

```sh
pip install -e '.[data]'
code-data HuggingFaceFW/fineweb --subset sample-10BT --revision main \
  --count 10000 --out data/corpus.jsonl
code-train configs/pretrain.json --device cuda --out runs/pretrain-large
```

Freeze an immutable dataset revision instead of `main` for research. Respect the dataset license. The larger config uses a public GPT-2 tokenizer and random 14-layer Llama weights. Edit its data, tokenizer, model and budget fields; parameter count is recorded at runtime. Paths to data are relative to the config. No Cornell or private model access is needed. CPU is the default; CUDA and Apple MPS are selectable. Training is single-device FP32. Only the tiny CPU workflow has been run for this refactor.

## Data and measurement

Function rows supply `id`, `family`, `split`, `code`, the required `renamed`/`generated` views, and `cases` with literal `call`/`answer` strings. See `examples/functions.jsonl`. Supply frozen, behaviorally checked variants and answers: this loader checks syntax, not execution. Group related functions/clones into families before splitting; families cannot cross train/test.

Documents repeat in fixed order. EOS packing carries tails into the next pass; boundaries can cut pairs. With a background corpus, alternating full blocks give exactly 50:50 input tokens. Variable-length banks can still change source exposure. Input tokens equal updates × batch × accumulation × context; CLM predicts one fewer target per block. These are processed-token budgets, not unique-data counts.

Evaluation measures token-weighted NLL and, for code, greedy complete-literal correctness. Types and dictionary order matter. Text is scored in overlapping windows; code must fit its context. Unstable answer-token boundaries are rejected.
