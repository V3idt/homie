import tempfile
import unittest
from pathlib import Path

import benchmark
import numpy as np

from cifar_benchmark import gradients, initialize


class BenchmarkTests(unittest.TestCase):
    def test_rankers_receive_the_same_numeric_candidates(self):
        configs = [{"alpha": alpha, "until_block": 6} for alpha in (0.2, 0.5, 1.0)]

        class Models:
            def chat_json(self, instructions, state, response_format, *, reasoning):
                if "candidates" not in state:
                    return {"candidates": configs}
                self.options = state["candidates"]
                self.context = {key: value for key, value in state.items() if key != "candidates"}
                return {"ranking": ["A", "B", "C"]}

            def choose(self, state, instructions, options):
                self.jev_options = options
                self.jev_context = state
                return [{"id": key, "probability": p} for key, p in zip("CBA", (0.6, 0.3, 0.1))], .6

        models = Models()
        with tempfile.TemporaryDirectory() as directory:
            slate = benchmark.prepare_slate(models, "mixup", 1, Path(directory))
        self.assertEqual(models.options, models.jev_options)
        self.assertEqual(models.context, models.jev_context)
        self.assertEqual(set(models.options.values()), {benchmark.config_key(c) for c in configs})
        self.assertEqual(slate["jev_ranking"][0]["id"], "C")

    def test_pilot_uses_only_shortlisted_candidates_and_applies_accuracy_guard(self):
        candidates = {label: {"rates": [.01 * i] * 8} for i, label in enumerate("ABC", 1)}
        slate = {
            "paper": "sgdr",
            "candidates": candidates,
            "model_ranking": ["B", "C", "A"],
            "jev_ranking": [{"id": label} for label in "ABC"],
        }

        def row(early, final):
            return [{"early_accuracy": early, "final_accuracy": final, "nll": 1.0}]

        scores = {"{}": row(.40, .45)}
        for label, (early, final) in zip("ABC", ((.42, .43), (.41, .45), (.44, .46))):
            scores[benchmark.config_key(candidates[label])] = row(early, final)
        choices = benchmark.pilot_picks([slate], scores)
        selected = choices[0]["selected"]
        self.assertEqual(selected, {"jev": "A", "model": "B",
                                    "jev_plus_pilot": "B", "model_plus_pilot": "C"})
        random_pilot = benchmark.summarize(choices, scores)["sgdr"]["random_plus_pilot"]
        self.assertAlmostEqual(random_pilot["early_accuracy"], .43)
        self.assertAlmostEqual(random_pilot["final_accuracy"], (.45 + .46 + .46) / 3)
        self.assertEqual(random_pilot["nll"], 1.0)

    def test_gradient_with_soft_targets(self):
        rng = np.random.default_rng(731)
        inputs = rng.standard_normal((8, 192))
        targets = rng.dirichlet(np.ones(10), size=len(inputs))
        parameters = [value.astype(np.float64) for value in initialize(rng)]
        _, expected = gradients(inputs, targets, parameters)
        for parameter, derivative in zip(parameters, expected):
            index = np.unravel_index(np.abs(derivative).argmax(), derivative.shape)
            original = parameter[index]
            epsilon = 1e-6
            parameter[index] = original + epsilon
            high, _ = gradients(inputs, targets, parameters)
            parameter[index] = original - epsilon
            low, _ = gradients(inputs, targets, parameters)
            parameter[index] = original
            self.assertAlmostEqual(derivative[index], (high - low) / (2 * epsilon), places=6)


if __name__ == "__main__":
    unittest.main()
