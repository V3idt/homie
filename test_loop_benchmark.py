import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hunch import OpenRouter
from loop_benchmark import compare_trial


class LoopBenchmarkTests(unittest.TestCase):
    def test_same_model_follows_exact_prompts_and_gets_actual_scores(self):
        model = OpenRouter("test", "big-model", "jev")
        measured = []

        def chat(content):
            return {"choices": [{"message": {"content": json.dumps(content)}}]}

        decision = {"answers": {"next_route": {
            "type": "choice", "probabilities": {"route_1": .2, "route_2": .8},
        }}}
        responses = [
            chat({"alpha": .2, "until_block": 8}),
            chat({"ideas": ["Use light mixing", "End mixing early"]}),
            decision,
            chat({"configurations": [{"alpha": .3, "until_block": 3}, {"alpha": .3, "until_block": 4}]}),
            chat({"ideas": ["Use heavy mixing", "Keep mixing one block longer"]}),
            decision,
            chat({"configurations": [{"alpha": .3, "until_block": 5}]}),
        ]

        def measure(training, validation, configs, seeds, workers, cache):
            scores = {}
            for key, config in configs.items():
                until_block = config["until_block"]
                measured.append(until_block)
                scores[key] = [{"early_accuracy": .4, "final_accuracy": until_block / 10, "nll": 1.0}]
            return scores

        with tempfile.TemporaryDirectory() as directory, patch.object(
            model, "post", side_effect=responses
        ) as requests, patch("loop_benchmark.measure", measure):
            result = compare_trial(model, "mixup", 1, 2, None, None, {}, Path(directory))

        calls = [call.args for call in requests.call_args_list]
        self.assertEqual([endpoint for endpoint, _ in calls], [
            "v1/chat/completions", "v1/chat/completions", "alpha/decisions",
            "v1/chat/completions", "v1/chat/completions", "alpha/decisions", "v1/chat/completions",
        ])
        problem = calls[2][1]["state"]["problem"]
        idea_prompt = "come up with multiple ideas and routes, on what the best fit people to solve this, would come up with to solve this"
        expected = {
            0: "solve this probelm",
            1: idea_prompt,
            3: "go in this route [End mixing early]",
            4: idea_prompt,
            6: "go in this route [Keep mixing one block longer]",
        }
        for index, prompt in expected.items():
            call = calls[index][1]
            self.assertEqual(call["model"], "big-model")
            self.assertEqual(len(call["messages"]), 1)
            message = call["messages"][0]
            self.assertEqual(message["role"], "user")
            context, actual_prompt = message["content"].rsplit("\n\n", 1)
            self.assertEqual(actual_prompt, prompt)
            if index < 4:
                self.assertEqual(context, problem)
            else:
                self.assertIn('"final_accuracy": 0.4', context)

        for index in (2, 5):
            judge = calls[index][1]
            self.assertEqual(judge["model"], "jev")
            self.assertEqual(judge["questions"]["next_route"]["instructions"],
                             "which of these routes is most likely to reach a solution to the problem?")
        self.assertNotIn("previous_attempts", calls[2][1]["state"])
        self.assertEqual(calls[5][1]["state"]["previous_attempts"][0], result["rounds"][0]["attempt"])
        self.assertEqual(measured, [3, 4, 5])
        self.assertEqual(result["direct"]["config"], {"alpha": .2, "until_block": 8})
        self.assertEqual(result["hunch"]["config"], {"alpha": .3, "until_block": 5})


if __name__ == "__main__":
    unittest.main()
