"""Compare a one-answer solver with a Jev loop that learns from measured results."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random

from benchmark import (
    CANDIDATES, JUDGE, PAPERS, RESEARCHER, TRAINING, array_response, average,
    candidate_config, candidate_set, config_key, measure, object_schema, objective,
    retry, write_json,
)
from cifar_benchmark import PILOT_SEEDS, TEST_SEEDS, load_dataset
from hunch import OpenRouter


IDEA_MODEL = "nvidia/nemotron-3.5-lightning:free"


def saved(path, action):
    if path.exists():
        return json.loads(path.read_text())
    result = action()
    write_json(path, result)
    return result


def solve(model, problem, fields, guidance=None):
    instructions = None
    if guidance is not None:
        instructions = (
            "Solve the problem by applying this one selected idea. "
            "Use the measured results to refine it. Return one configuration.\n"
            + json.dumps(guidance)
        )
    response_format = {"type": "json_schema", "json_schema": {
        "name": "one_solution", "strict": True, "schema": object_schema(fields)
    }}
    return candidate_config(
        model.chat_json(instructions, problem, response_format, reasoning=False), fields
    )


def suggest(proposer, state, fields):
    schema = array_response("candidate_set", "candidates", object_schema(fields))["json_schema"]["schema"]
    result = proposer.post("v1/chat/completions", {
        "model": proposer.researcher,
        "messages": [
            {"role": "system", "content": (
                f"Suggest {CANDIDATES} distinct numeric configurations to try next. "
                "Use the observed scores and the goal. Exclude the control and previously "
                "tried settings. Submit the configurations using the requested tool."
            )},
            {"role": "user", "content": json.dumps(state)},
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "submit_candidates", "parameters": schema},
        }],
        "tool_choice": {"type": "function", "function": {"name": "submit_candidates"}},
        "max_tokens": 2000,
        "reasoning": {"enabled": False},
    })
    try:
        calls = result["choices"][0]["message"]["tool_calls"]
        if len(calls) != 1 or calls[0]["function"]["name"] != "submit_candidates":
            raise ValueError("Expected one candidate submission")
        response = json.loads(calls[0]["function"]["arguments"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("Idea model did not submit candidates") from error
    candidates = candidate_set(response, fields)
    tried = {config_key(attempt["config"]) for attempt in state["tries"]}
    if any(config_key(config) in tried for config in candidates):
        raise ValueError("Idea model repeated a previously measured configuration")
    return candidates


def compare_trial(solver, proposer, paper, trial, rounds, training, validation, control, directory):
    spec = PAPERS[paper]
    fields = spec["fields"]
    problem = TRAINING + "\n\n" + spec["goal"]
    directory.mkdir(parents=True, exist_ok=True)

    def try_config(config, name):
        row = measure(training, validation, {"candidate": config}, PILOT_SEEDS, 2,
                      directory / f"{name}-validation.json")
        return {"config": config, "validation": average(row["candidate"])}

    direct = saved(directory / "direct.json", lambda: retry(lambda: solve(solver, problem, fields)))
    attempts = [try_config(direct, "direct")]
    decisions = []
    print(f"{paper} {trial}: direct answer measured", flush=True)

    for round_number in range(1, rounds + 1):
        name = f"round-{round_number}"
        state = {"problem": problem, "control_validation": control, "tries": attempts}
        candidates = saved(directory / f"{name}-ideas.json", lambda: retry(
            lambda: suggest(proposer, state, fields)
        ))
        Random(f"{paper}/{trial}/{round_number}").shuffle(candidates)
        options = dict(zip(("A", "B", "C"), candidates))

        def rank():
            ranking, confidence = retry(lambda: solver.choose(
                state,
                "Which of these specific configurations should be tried next to improve "
                "the measured scores for this problem? Use the recorded validation results.",
                {label: config_key(config) for label, config in options.items()},
            ))
            return {"ranking": ranking, "confidence": confidence}

        decision = saved(directory / f"{name}-ranking.json", rank)
        winner = decision["ranking"][0]["id"]
        guidance = {"selected_idea": options[winner], "control_validation": control, "tries": attempts}

        def try_idea():
            tried = {config_key(attempt["config"]) for attempt in attempts}
            config = solve(solver, problem, fields, guidance)
            if config_key(config) in tried:
                config = solve(solver, problem, fields, {
                    **guidance,
                    "correction": "Your answer repeats a measured configuration. Return the exact settings in selected_idea for this trial.",
                })
            if config_key(config) in tried:
                raise ValueError("Solver repeated a previously measured configuration")
            return config

        config = saved(directory / f"{name}-solution.json", lambda: retry(try_idea))
        attempts.append(try_config(config, name))
        decisions.append({**decision, "ideas": options, "winner": winner, "attempt": attempts[-1]})
        print(f"{paper} {trial}: round {round_number} built on Jev's pick {winner}", flush=True)

    best = max(range(len(attempts)), key=lambda i: objective(paper, attempts[i]["validation"], control))
    return {"paper": paper, "trial": trial, "direct": attempts[0],
            "rounds": decisions, "best_attempt": best, "hunch": attempts[best]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--papers", choices=PAPERS, nargs="+", default=list(PAPERS))
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--researcher", default=RESEARCHER)
    parser.add_argument("--idea-model", default=IDEA_MODEL)
    parser.add_argument("--judge", default=JUDGE)
    args = parser.parse_args()
    if min(args.trials, args.rounds) < 1 or len(set(args.papers)) != len(args.papers):
        parser.error("Use positive trial and round counts and select each paper once")
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key.startswith("sk-or-"):
        parser.error("Set OPENROUTER_API_KEY first")
    if not args.archive.is_file():
        parser.error("The CIFAR-10 archive was not found")
    args.output.mkdir(parents=True, exist_ok=True)
    setup = {
        "archive": str(args.archive.resolve()), "papers": args.papers,
        "trials": args.trials, "rounds": args.rounds, "solver": args.researcher,
        "proposer": args.idea_model, "judge": args.judge,
        "pilot_seeds": list(PILOT_SEEDS), "test_seeds": list(TEST_SEEDS),
    }
    if saved(args.output / "setup.json", lambda: setup) != setup:
        parser.error("Existing output belongs to a different experiment")
    solver = OpenRouter(key, args.researcher, args.judge)
    proposer = OpenRouter(key, args.idea_model, args.judge)
    training, validation, test = load_dataset(args.archive)
    control = average(measure(
        training, validation, {"{}": {}}, PILOT_SEEDS, 2, args.output / "control-validation.json"
    )["{}"])

    jobs = [(paper, number) for paper in args.papers for number in range(1, args.trials + 1)]
    trials = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {}
        for paper, number in jobs:
            directory = args.output / f"{paper}-{number}"
            job = pool.submit(compare_trial, solver, proposer, paper, number, args.rounds,
                              training, validation, control, directory)
            futures[job] = (paper, number)
        for job in as_completed(futures):
            try:
                trials.append(job.result())
            except ValueError as error:
                parser.exit(1, f"{futures[job]}: {error}\n")
    trials.sort(key=lambda row: (row["paper"], row["trial"]))
    picks = saved(args.output / "locked-picks.json", lambda: trials)
    if picks != trials:
        parser.error("Cached choices differ from the locked picks")

    configs = {"{}": {}}
    for trial in picks:
        configs.update((config_key(trial[arm]["config"]), trial[arm]["config"])
                       for arm in ("direct", "hunch"))
    print("Picks locked. Scoring them on fresh data.", flush=True)
    measured = measure(training, test, configs, TEST_SEEDS, 4, args.output / "held-out.json")
    test_control = average(measured["{}"])
    results = {"setup": setup, "validation_control": control, "test_control": test_control, "trials": []}
    for trial in picks:
        scores = {arm: average(measured[config_key(trial[arm]["config"])]) for arm in ("direct", "hunch")}
        score = {arm: objective(trial["paper"], row, test_control) for arm, row in scores.items()}
        winner = ("hunch" if score["hunch"] > score["direct"] else
                  "direct" if score["direct"] > score["hunch"] else "tie")
        results["trials"].append({**trial, "test": scores, "winner": winner})
        print(f"{trial['paper']} {trial['trial']}: {winner} on fresh data", flush=True)
    write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()
