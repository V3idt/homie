"""Compare a direct answer with the same model following routes chosen by Jev."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmark import (
    JUDGE, PAPERS, RESEARCHER, TRAINING, average, candidate_config, config_key,
    measure, object_schema, objective, retry, write_json,
)
from cifar_benchmark import PILOT_SEEDS, TEST_SEEDS, load_dataset
from homie import OpenRouter


DIRECT_PROMPT = "solve this probelm"
ROUTES_PROMPT = "come up with multiple ideas and routes, on what the best fit people to solve this, would come up with to solve this"
JEV_PROMPT = "which of these routes is most likely to reach a solution to the problem?"
FOLLOW_PROMPT = "go in this route [{route}]"
ROUTES_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "research_ideas", "strict": True, "schema": object_schema({
        "ideas": {"type": "array", "items": {
            "type": "string", "description": "An approach to the paper problem and what to try.",
        }, "minItems": 2, "maxItems": 255},
    }),
}}


def saved(path, action):
    if path.exists():
        return json.loads(path.read_text())
    result = action()
    write_json(path, result)
    return result


def solve(model, context, prompt, fields):
    response_format = {"type": "json_schema", "json_schema": {
        "name": "one_solution", "strict": True, "schema": object_schema(fields),
    }}
    response = model.chat_json(None, f"{context}\n\n{prompt}", response_format, reasoning=False)
    return candidate_config(response, fields)


def suggest(model, context):
    response = model.chat_json(None, f"{context}\n\n{ROUTES_PROMPT}", ROUTES_FORMAT, reasoning=False)
    routes = response.get("ideas") if isinstance(response, dict) else None
    if (not isinstance(routes, list) or not 2 <= len(routes) <= 255
            or not all(isinstance(route, str) and route.strip() for route in routes)
            or len({route.strip() for route in routes}) != len(routes)):
        raise ValueError("The researcher must return multiple distinct routes")
    return routes


def follow(model, context, route, fields):
    response_format = {"type": "json_schema", "json_schema": {
        "name": "route_trials", "strict": True, "schema": object_schema({
            "configurations": {"type": "array", "items": object_schema(fields),
                               "minItems": 1, "maxItems": 4,
                               "description": "Settings to train and measure for the selected route."},
        }),
    }}
    prompt = FOLLOW_PROMPT.format(route=route)
    response = model.chat_json(None, f"{context}\n\n{prompt}", response_format, reasoning=False)
    configs = response.get("configurations") if isinstance(response, dict) else None
    if not isinstance(configs, list) or not 1 <= len(configs) <= 4:
        raise ValueError("The researcher must return one to four settings to run")
    return [candidate_config(config, fields) for config in configs]


def compare_trial(model, paper, trial, rounds, training, validation, control, directory):
    spec = PAPERS[paper]
    fields = spec["fields"]
    problem = TRAINING + "\n\n" + spec["goal"]
    directory.mkdir(parents=True, exist_ok=True)

    direct = saved(directory / "direct.json", lambda: retry(
        lambda: solve(model, problem, DIRECT_PROMPT, fields)
    ))
    print(f"{paper} {trial}: direct answer ready", flush=True)

    attempts = []
    decisions = []
    for round_number in range(1, rounds + 1):
        name = f"round-{round_number}"
        state = {"problem": problem}
        context = problem
        if attempts:
            state.update(control_validation=control, previous_attempts=attempts)
            context += "\n\nPrevious routes and measured validation scores:\n" + json.dumps({
                "control_validation": control, "previous_attempts": attempts,
            })
        routes = saved(directory / f"{name}-routes.json", lambda: retry(
            lambda: suggest(model, context)
        ))
        options = {f"route_{i}": route for i, route in enumerate(routes, 1)}

        def rank():
            ranking, confidence = retry(lambda: model.choose(state, JEV_PROMPT, options))
            return {"ranking": ranking, "confidence": confidence}

        decision = saved(directory / f"{name}-ranking.json", rank)
        winner = decision["ranking"][0]["id"]
        route = options[winner]
        configs = saved(directory / f"{name}-solution.json", lambda: retry(
            lambda: follow(model, context, route, fields)
        ))
        candidates = {config_key(config): config for config in configs}
        scores = measure(training, validation, candidates, PILOT_SEEDS, 2,
                         directory / f"{name}-validation.json")
        tested = [{"config": config, "validation": average(scores[key])}
                  for key, config in candidates.items()]
        best = max(tested, key=lambda row: objective(paper, row["validation"], control))
        attempts.append({"route": route, "tested": tested, **best})
        decisions.append({**decision, "routes": options, "winner": winner, "attempt": attempts[-1]})
        print(f"{paper} {trial}: round {round_number} ran {len(tested)} settings "
              f"from Jev's pick {winner}", flush=True)

    return {"paper": paper, "trial": trial, "direct": {"config": direct},
            "rounds": decisions, "homie": attempts[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--papers", choices=PAPERS, nargs="+", default=list(PAPERS))
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--researcher", default=RESEARCHER)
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
        "trials": args.trials, "rounds": args.rounds, "researcher": args.researcher,
        "judge": args.judge,
        "pilot_seeds": list(PILOT_SEEDS), "test_seeds": list(TEST_SEEDS),
    }
    if saved(args.output / "setup.json", lambda: setup) != setup:
        parser.error("Existing output belongs to a different experiment")
    model = OpenRouter(key, args.researcher, args.judge)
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
            job = pool.submit(compare_trial, model, paper, number, args.rounds,
                              training, validation, control, directory)
            futures[job] = (paper, number)
        for job in as_completed(futures):
            try:
                trials.append(job.result())
            except ValueError as error:
                parser.exit(1, f"{futures[job]}: {error}\n")
    trials.sort(key=lambda row: (row["paper"], row["trial"]))
    picks = saved(args.output / "locked-picks.json", lambda: trials)
    for pick in picks:
        previous_name = "taste" if "taste" in pick else "hunch"
        if "homie" not in pick and previous_name in pick:
            pick["homie"] = pick.pop(previous_name)
    if picks != trials:
        parser.error("Cached choices differ from the locked picks")

    configs = {"{}": {}}
    for trial in picks:
        configs.update((config_key(trial[arm]["config"]), trial[arm]["config"])
                       for arm in ("direct", "homie"))
    print("Picks locked. Scoring them on fresh data.", flush=True)
    measured = measure(training, test, configs, TEST_SEEDS, 4, args.output / "held-out.json")
    test_control = average(measured["{}"])
    results = {"setup": setup, "validation_control": control, "test_control": test_control, "trials": []}
    for trial in picks:
        scores = {arm: average(measured[config_key(trial[arm]["config"])]) for arm in ("direct", "homie")}
        score = {arm: objective(trial["paper"], row, test_control) for arm, row in scores.items()}
        winner = ("homie" if score["homie"] > score["direct"] else
                  "direct" if score["direct"] > score["homie"] else "tie")
        results["trials"].append({**trial, "test": scores, "winner": winner})
        print(f"{trial['paper']} {trial['trial']}: {winner} on fresh data", flush=True)
    write_json(args.output / "results.json", results)


if __name__ == "__main__":
    main()
