"""Small CPU fixtures for the scientific contrasts and causal training loss."""
from collections import Counter
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from code_reuse.data import batches, blocks, check_splits, documents
from code_reuse.strategies import STRATEGIES, literal


def source(name="a", split="train"):
    return dict(id=name, family=name, split=split,
                code=f"def f(x):\n    return x + 1  # {name}",
                renamed=f"def f(n):\n    return n + 1  # {name}",
                generated=f"def f(x):\n    return 1 + x  # {name}",
                cases=[dict(call="f(2)", answer="3"), dict(call="f(5)", answer="6")])


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(c) for c in text]


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "data.jsonl"

    def write(self, rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_case_contrasts(self):
        row = source()
        repeat, rename, new = [STRATEGIES[k].pairs(row)[0]
                               for k in ("repeat", "rename", "new_inputs")]
        self.assertEqual(repeat[0], repeat[1])
        self.assertEqual(repeat[0], rename[0])
        self.assertEqual(rename[0], new[0])
        self.assertEqual(rename[1].split("\n\nassert")[0], new[1].split("\n\nassert")[0])
        self.assertTrue(rename[1].endswith("assert f(2) == 3"))
        self.assertTrue(new[1].endswith("assert f(5) == 6"))
        for field in ("call", "answer"):
            changed = source(); changed["cases"][1][field] = changed["cases"][0][field]
            with self.assertRaises(ValueError):
                STRATEGIES["new_inputs"].pairs(changed)
        for strategy, field in (("rename", "renamed"), ("new_inputs", "renamed"), ("generated", "generated")):
            changed = source(); changed[field] = changed["code"] + "\n# cosmetic only"
            with self.assertRaises(ValueError):
                STRATEGIES[strategy].pairs(changed)

    def test_typed_literal_scoring(self):
        self.assertNotEqual(literal("True"), literal("1"))
        self.assertNotEqual(literal("[1]"), literal("(1,)"))
        self.assertNotEqual(literal("{'a': 1, 'b': [2]}"), literal("{'b': [2], 'a': 1}"))
        self.assertEqual(literal("{'a': 1, 'b': [2]}"), literal("{ 'a': 1, 'b': [2] }"))
        for text in ("1; print('bad')", "__import__('os')", "[x for x in []]", "1 # comment\n2"):
            with self.assertRaises(ValueError):
                literal(text)

    def test_placement_preserves_content_and_deranges_sources(self):
        rows = [source(str(i)) for i in range(4)]
        self.write(rows)
        for strategy in ("original", "generated"):
            together = list(documents(self.path, strategy, "together", 230)())
            apart = list(documents(self.path, strategy, "apart", 230)())
            self.assertEqual(Counter(together), Counter(apart))
            self.assertEqual(len(apart), 4 * len(rows))
            self.assertEqual(together[1::2], apart[1::2])
            for left, right in zip(apart[::2], apart[1::2]):
                self.assertNotEqual(left.split("# ")[1].splitlines()[0],
                                    right.split("# ")[1].splitlines()[0])
                self.assertEqual(left.split("assert ")[1], right.split("assert ")[1])

    def test_packing_carries_tail_across_repeated_passes(self):
        stream = blocks(lambda: iter(["ab", "c"]), CharacterTokenizer(), 4)
        self.assertEqual(list(itertools.islice(stream, 3)),
                         [[97, 98, 0, 99], [0, 97, 98, 0], [99, 0, 97, 98]])
        with self.assertRaises(ValueError):
            next(blocks(lambda: iter([]), CharacterTokenizer(), 4))

    def test_mixture_keeps_background_identical(self):
        observed = []
        for code in ("a", "longer"):
            primary = blocks(lambda: iter([code]), CharacterTokenizer(), 4)
            background = blocks(lambda: iter(["web"]), CharacterTokenizer(), 4)
            iterator, background_seen = batches(primary, background, 4), []
            for _ in range(3):
                batch = next(iterator)
                self.assertEqual(len(batch), 4)
                self.assertEqual(sum(len(x) for x in batch[::2]), 8)
                self.assertEqual(sum(len(x) for x in batch[1::2]), 8)
                background_seen.extend(batch[1::2])
            observed.append(background_seen)
        self.assertEqual(*observed)

    def test_text_windows_score_each_target_once(self):
        from code_reuse.evaluate import samples
        windows = list(samples(dict(text="abcdefghij"), CharacterTokenizer(), 4))
        targets = [token for ids, _, _ in windows for token in ids[1:]]
        self.assertEqual(targets, [ord(c) for c in "bcdefghij"] + [0])

    def test_split_leakage_and_duplicate_sources_rejected(self):
        first, second = source(), source("b", "test")
        second["family"] = first["family"]
        for rows in ([first, second], [first, first]):
            self.write(rows)
            with self.assertRaises(ValueError):
                check_splits(self.path)

    def test_tiny_llama_shifts_once_and_backpropagates(self):
        import torch
        from code_reuse.model import initialize, tokenizer
        torch.set_num_threads(1)
        torch.manual_seed(7)
        tok = tokenizer("byte")
        model = initialize(dict(hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2), tok, 8)
        ids = torch.tensor([[3, 4, 5, 6]])
        output = model(ids, labels=ids)
        expected = torch.nn.functional.cross_entropy(output.logits[:, :-1].reshape(-1, len(tok)),
                                                     ids[:, 1:].reshape(-1))
        torch.testing.assert_close(output.loss, expected)
        output.loss.backward()
        gradient = model.get_input_embeddings().weight.grad
        self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().sum() > 0)
        checkpoint = Path(self.directory.name) / "checkpoint"
        model.config.eos_token_id = tok.eos_token_id + 1
        model.save_pretrained(checkpoint)
        with self.assertRaisesRegex(ValueError, "EOS"):
            initialize({}, tok, 8, checkpoint)


if __name__ == "__main__":
    unittest.main()
