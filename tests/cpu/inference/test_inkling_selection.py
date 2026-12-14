"""Offline checks for paired Inkling MMLU-Pro CS selection, option masking, padding and rejection of incomplete runs."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import pytest
import torch

from tests.common.repo import load_script_module

KIT = Path(__file__).resolve().parents[3] / "scripts" / "after_training" / "inkling2_eval"
with pytest.MonkeyPatch.context() as aliases:
    layout = load_script_module("scripts/after_training/inkling2_eval/layout.py")
    aliases.setitem(sys.modules, "layout", layout)
    reader = load_script_module("scripts/after_training/inkling2_eval/reader.py")
    aliases.setitem(sys.modules, "reader", reader)
    evaluation = load_script_module("scripts/after_training/inkling2_eval/eval_inkling.py")
    paired = load_script_module("scripts/after_training/inkling2_eval/white_pair.py")


class ToyTokenizer:
    def __init__(self):
        self.prompts = []

    def encode(self, prompt, add_special_tokens):
        if len(prompt) == 1 and prompt in evaluation.LETTERS:
            return SimpleNamespace(ids=[ord(prompt) - ord("A") + 32])
        self.prompts.append(prompt)
        return SimpleNamespace(ids=[15] * min(len(prompt), 200))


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
        self.assertEqual(len(paired.shapes()), 961)
        fold = layout.read(KIT / "layers.json")["fold"]
        self.assertEqual(len(fold), 288)
        self.assertEqual(paired.root_digest({k: v["raw"] for k, v in fold.items()}), paired.RAW_FOLD)
        self.assertEqual(
            paired.root_digest({k: v["runtime"] for k, v in fold.items()}),
            layout.read(KIT / "expected.json")["effective_fold"],
        )

    def test_answer_key_never_enters_input(self):
        case = {
            "id": "a",
            "question_id": 10356,
            "source": "ori_mmlu-college_computer_science",
            "question": "Which complexity class contains SAT?",
            "options": ["P", "NP", "L", "NL", "BPP", "NC"],
            "answer_index": 1,
        }
        a, b = ToyTokenizer(), ToyTokenizer()
        seeds = [41, 42, 43]
        data, targets = evaluation.build_examples([case], seeds, a)
        other, changed = evaluation.build_examples([{**case, "answer_index": 4}], seeds, b)
        self.assertEqual(a.prompts, b.prompts)
        self.assertEqual(data, other)
        for seed in seeds:
            self.assertIn("B. NP", a.prompts[0])
            self.assertNotEqual(targets[seed, "a"], changed[seed, "a"])
            self.assertEqual(data[seed, "a"][0], 6)
        with self.assertRaises(ValueError):
            evaluation.build_examples([case], [41, 41], a)

    def test_right_padding_and_variable_option_masking(self):
        # Item 'd' ends on token 41 ('J'), which is outside its 4 offered options (32..35 -> argmax 0).
        data = {"a": (10, [5, 6, 7, 41]), "b": (4, [34]), "c": (6, [100, 37]), "d": (4, [100, 9, 41])}
        self.assertEqual(evaluation.predict(ToyModel(), data, lambda _: True, "cpu"), {"a": 9, "b": 2, "c": 5, "d": 0})
        with self.assertRaises(ValueError):
            evaluation.predict(ToyModel(), data, lambda _: False, "cpu")
        self.assertEqual(list(evaluation.batches({"one": (4, [0] * 4096), "two": (4, [3])})), [["two"], ["one"]])
        with self.assertRaises(ValueError):
            list(evaluation.batches({"bad": (4, [1] * 4097)}))

    def test_score_covers_all_items_and_seeds(self):
        truth = {(seed, f"item_{i}"): ("ori_mmlu-cs", i % 6, 6) for seed in [41, 42, 43] for i in range(10)}
        pred = {k: (ans if int(k[1].split("_")[1]) < 7 else (ans + 1) % 6) for k, (_, ans, _) in truth.items()}
        for arm in ["base", "next"]:
            result = evaluation.aggregate(arm, truth, pred)
            self.assertAlmostEqual(result["value"], 70.0)
            self.assertAlmostEqual(result["accuracy"], 0.7)
            self.assertEqual(result["unique_items"], 10)
            self.assertEqual(result["repeats"], 3)
            self.assertEqual(len(result["rows"]), 30)
        with self.assertRaises(ValueError):
            evaluation.aggregate("base", truth, {**pred, next(iter(pred)): 6})
        pred.popitem()
        with self.assertRaises(ValueError):
            evaluation.aggregate("base", truth, pred)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
