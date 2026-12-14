"""Offline checks for paired Inkling selection, answer alignment and rejection of incomplete runs."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main

import torch

KIT = Path(__file__).resolve().parents[3] / "scripts" / "after_training" / "inkling2_eval"
sys.path.insert(0, str(KIT))
from eval_inkling import COUNT, DOMAINS, LETTERS, aggregate, batches, build_examples, permutation, predict
from layout import read
from white_pair import RAW_FOLD, root_digest, shapes

sys.path.pop(0)


class ToyTokenizer:
    def __init__(self):
        self.prompts = []

    def encode(self, prompt, add_special_tokens):
        if len(prompt) == 1 and prompt in LETTERS:
            return SimpleNamespace(ids=[ord(prompt) - ord("A") + 32])
        self.prompts.append(prompt)
        return SimpleNamespace(ids=[15] * len(prompt))


class ToyModel:
    def model(self, input_ids, use_cache, return_dict):
        return SimpleNamespace(last_hidden_state=input_ids.unsqueeze(-1))

    def lm_head(self, states):
        values = torch.zeros(len(states), 1, 200058)
        values.scatter_(2, states, 1.0)
        return values

    def logit_softcap(self, logits):
        return logits


class TestSelection(TestCase):
    def test_installed_tensor_inventory(self):
        self.assertEqual(len(shapes()), 961)
        fold = read(KIT / "layers.json")["fold"]
        self.assertEqual(len(fold), 288)
        self.assertEqual(root_digest({k: v["raw"] for k, v in fold.items()}), RAW_FOLD)
        self.assertEqual(
            root_digest({k: v["runtime"] for k, v in fold.items()}), read(KIT / "expected.json")["effective_fold"]
        )

    def test_answer_key_never_enters_input(self):
        case = {
            "id": "a",
            "domain": "lean",
            "context": "goal",
            "choices": ["north", "south", "west", "east"],
            "checked": [True, False, False, False],
        }
        a, b = ToyTokenizer(), ToyTokenizer()
        seeds = [41, 42, 43]
        data, targets = build_examples([case], seeds, a)
        other, changed = build_examples([{**case, "checked": [False, True, False, False]}], seeds, b)
        self.assertEqual(a.prompts, b.prompts)
        self.assertEqual(data, other)
        for i, seed in enumerate(seeds):
            letter = LETTERS[targets[seed, "a"][1]]
            self.assertIn(letter + ".\nnorth", a.prompts[i])
            self.assertNotEqual(targets[seed, "a"], changed[seed, "a"])
            self.assertEqual(sorted(permutation("a", seed)), list(range(4)))
        with self.assertRaises(ValueError):
            build_examples([case], [41, 41], a)

    def test_right_padding_uses_true_last_index(self):
        data = {"a": [5, 6, 7, 35], "b": [34], "c": [100, 32], "d": [100, 9, 33]}
        self.assertEqual(predict(ToyModel(), data, lambda _: True, "cpu"), {"a": 3, "b": 2, "c": 0, "d": 1})
        with self.assertRaises(ValueError):
            predict(ToyModel(), data, lambda _: False, "cpu")
        self.assertEqual(list(batches({"one": [0] * 4096, "two": [3]})), [["two"], ["one"]])
        with self.assertRaises(ValueError):
            list(batches({"bad": [1] * 4097}))

    def test_score_covers_every_domain_and_seed(self):
        truth = {
            (seed, domain + str(i)): (domain, i % 4)
            for seed in [41, 42, 43]
            for domain in DOMAINS
            for i in range(COUNT)
        }
        pred = {k: (i if d == "lean" else (i + 1) % 4) for k, (d, i) in truth.items()}
        for arm in ["base", "next"]:
            result = aggregate(arm, truth, pred)
            self.assertEqual(result["value"], 0.5)
            self.assertEqual(result["unique_items"], 2 * COUNT)
            self.assertEqual(result["repeats"], 3)
            self.assertEqual(len(result["rows"]), 6 * COUNT)
        with self.assertRaises(ValueError):
            aggregate("base", truth, {**pred, next(iter(pred)): 4})
        pred.popitem()
        with self.assertRaises(ValueError):
            aggregate("base", truth, pred)


if __name__ == "__main__":
    main()
