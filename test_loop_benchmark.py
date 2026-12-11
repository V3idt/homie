import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hunch import OpenRouter
from loop_benchmark import compare_trial, solve


class LoopBenchmarkTests(unittest.TestCase):
    def test_direct_solver_receives_only_the_problem(self):
        model = OpenRouter("test", "solver", "judge")
        response = {"choices": [{"message": {"content": '{"alpha": 0.2, "until_block": 8}'}}]}
        fields = {
            "alpha": {"type": "number", "minimum": 0.05, "maximum": 2},
            "until_block": {"type": "integer", "minimum": 1, "maximum": 8},
        }
        problem = "Improve accuracy by choosing the mixup settings."
        with patch.object(model, "post", return_value=response) as request:
            self.assertEqual(solve(model, problem, fields), {"alpha": 0.2, "until_block": 8})
        self.assertEqual(request.call_args.args[1]["messages"], [{"role": "user", "content": problem}])

    def test_loop_tries_one_idea_and_feeds_back_its_actual_score(self):
        proposed = []
        prompts = []
        measured = []

        class Solver:
            def chat_json(self, instructions, problem, schema, *, reasoning):
                prompts.append(instructions)
                if instructions is None:
                    return {"alpha": 0.2, "until_block": 8}
                guidance = json.loads(instructions.split("\n", 1)[1])
                expected = {"selected_idea", "control_validation", "tries"}
                if len(prompts) == 3:
                    expected.add("correction")
                if set(guidance) != expected:
                    raise AssertionError(guidance)
                if len(prompts) == 2:
                    return guidance["tries"][0]["config"]
                return guidance["selected_idea"]

            def choose(self, state, instructions, options):
                top = max(options, key=lambda name: json.loads(options[name])["alpha"])
                return [{"id": top, "probability": .6}], .5

        def suggest(proposer, state, fields):
            snapshot = json.loads(json.dumps(state))
            proposed.append(snapshot)
            base = .2 if len(proposed) == 1 else .5
            return [{"alpha": round(base + i / 10, 2), "until_block": 8} for i in (1, 2, 3)]

        def measure(training, evaluation, configs, seeds, workers, cache):
            config = configs["candidate"]
            measured.append(config["alpha"])
            return {"candidate": [{"early_accuracy": .4, "final_accuracy": config["alpha"], "nll": 1.0}]}

        with tempfile.TemporaryDirectory() as directory, patch("loop_benchmark.suggest", suggest), patch(
            "loop_benchmark.measure", measure
        ):
            result = compare_trial(Solver(), None, "mixup", 1, 2, None, None, {}, Path(directory))
        self.assertEqual(measured, [.2, .5, .8])
        self.assertIsNone(prompts[0])
        self.assertEqual(len(prompts), 4)
        self.assertEqual(proposed[1]["tries"][-1]["validation"]["final_accuracy"], .5)
        self.assertEqual(result["best_attempt"], 2)
        self.assertEqual(result["hunch"]["config"]["alpha"], .8)


if __name__ == "__main__":
    unittest.main()
