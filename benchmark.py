"""Compare paper-derived training proposals on shared candidate lists."""

import argparse
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from random import Random
from statistics import mean
from time import sleep

from cifar_benchmark import PILOT_SEEDS, STEP_DECAY, TEST_SEEDS, load_dataset, train
from homie import OpenRouter


RESEARCHER = "nvidia/nemotron-3.5-super-vl:free"
JUDGE = "typesafe/jev-1.14"
CANDIDATES = 3
FINAL_TOLERANCE = 0.005
METRICS = ("early_accuracy", "final_accuracy", "nll")
TRAINING = (
    "Train a small residual MLP on 10,000 CIFAR-10 images pooled to 8x8 RGB. Use "
    "SGD with momentum 0.9, weight decay 0.0005, batch size 128, and 256 updates. "
    "Eight blocks last 32 updates each. The control uses ordinary one-hot targets "
    f"and these per-block learning rates: {list(STEP_DECAY)}."
)
PAPERS = {
    "sgdr": {
        "name": "SGDR",
        "source": "https://arxiv.org/abs/1608.03983",
        "goal": (
            "Choose the eight block learning rates to maximize mean accuracy at updates "
            "64 and 128. Final accuracy at update 256 must be within 0.5 percentage points "
            "below the control or higher. If none qualify, prefer highest final accuracy."
        ),
        "fields": {"rates": {"type": "array", "items": {
            "type": "number", "minimum": 0.0005, "maximum": 0.2
        }, "minItems": 8, "maxItems": 8}},
    },
    "mixup": {
        "name": "Mixup",
        "source": "https://arxiv.org/abs/1710.09412",
        "goal": (
            "Maximize top-1 accuracy at update 256 using the control learning-rate schedule. "
            "Mix each batch with a shuffled copy, including its targets, using one mixing "
            "coefficient sampled from Beta(alpha, alpha). Choose alpha and the last block "
            "that uses mixing. Later blocks use ordinary inputs and targets."
        ),
        "fields": {"alpha": {"type": "number", "minimum": 0.05, "maximum": 2.0},
                   "until_block": {"type": "integer", "minimum": 1, "maximum": 8}},
    },
    "label-smoothing": {
        "name": "Label smoothing",
        "source": "https://arxiv.org/abs/1512.00567",
        "goal": (
            "Minimize clean test-label negative log likelihood at update 256 without "
            "losing more than 0.5 percentage points of final accuracy versus the control. "
            "If none qualify, prefer highest final accuracy. Use the control learning rates "
            "and train with (1 - epsilon) times the one-hot target plus epsilon/10 until "
            "the specified block, then use ordinary targets."
        ),
        "fields": {"epsilon": {"type": "number", "minimum": 0.01, "maximum": 0.3},
                   "until_block": {"type": "integer", "minimum": 1, "maximum": 8}},
    },
}


def object_schema(fields):
    return {"type": "object", "properties": fields,
            "required": list(fields), "additionalProperties": False}


def array_response(name, key, items):
    schema = {"type": "array", "items": items, "minItems": CANDIDATES, "maxItems": CANDIDATES}
    return {"type": "json_schema", "json_schema": {
        "name": name, "strict": True, "schema": object_schema({key: schema})
    }}


def numeric(value, rule):
    integer = rule["type"] == "integer"
    return (
        (type(value) is int if integer else type(value) in (float, int))
        and rule["minimum"] <= value <= rule["maximum"]
    )


def candidate_config(config, fields):
    if not isinstance(config, dict) or config.keys() != fields.keys():
        raise ValueError("Candidate parameters do not match the benchmark")
    for key, rule in fields.items():
        value = config[key]
        if rule["type"] == "array":
            valid = isinstance(value, list) and len(value) == rule["minItems"] and all(
                numeric(v, rule["items"]) for v in value
            )
        else:
            valid = numeric(value, rule)
        if not valid:
            raise ValueError(f"Candidate has invalid {key}")
    return config


def candidate_set(raw, fields):
    configs = raw.get("candidates") if isinstance(raw, dict) else None
    if not isinstance(configs, list) or len(configs) != CANDIDATES:
        raise ValueError(f"Expected {CANDIDATES} candidates")
    for config in configs:
        candidate_config(config, fields)
    if len({config_key(config) for config in configs}) != len(configs):
        raise ValueError("Candidates must have distinct settings")
    if "rates" in fields and any(tuple(config["rates"]) == STEP_DECAY for config in configs):
        raise ValueError("The control is already included in the benchmark")
    return configs


def model_order(raw, options):
    order = raw.get("ranking") if isinstance(raw, dict) else None
    if (
        not isinstance(order, list) or len(order) != len(options)
        or not all(isinstance(option, str) for option in order)
        or set(order) != set(options)
    ):
        raise ValueError("Ranking must contain each candidate ID once")
    return order


def retry(action):
    for attempt in range(4):
        try:
            return action()
        except ValueError as error:
            if attempt == 3 or any(code in str(error) for code in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")):
                raise
            sleep(2 ** (attempt + 1))


def config_key(config):
    return json.dumps(config, sort_keys=True)


def write_json(path, data):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def prepare_slate(models, paper_id, index, output):
    path = output / f"{paper_id}-{index}.json"
    if path.exists():
        return json.loads(path.read_text())
    paper = PAPERS[paper_id]
    context = {"training": TRAINING, "goal": paper["goal"]}
    fields = paper["fields"]
    configs = retry(lambda: candidate_set(models.chat_json(
        f"Generate {CANDIDATES} distinct and plausible configurations for the objective. "
        "Give all numeric settings. Exclude the control configuration. Return only the requested JSON.",
        context, array_response("candidate_set", "candidates", object_schema(fields)),
        reasoning=False,
    ), fields))
    Random(f"{paper_id}/{index}").shuffle(configs)
    candidates = dict(zip(("A", "B", "C"), configs))
    options = {label: config_key(config) for label, config in candidates.items()}
    instructions = (
        "Rank these exact configurations by how likely they are to meet the goal under "
        "the given training setup. Use the numeric settings and the stated objective."
    )
    direct = retry(lambda: model_order(models.chat_json(
        instructions + " Return every candidate ID once, most promising first.",
        {**context, "candidates": options},
        array_response("candidate_ranking", "ranking", {"type": "string", "enum": list(options)}),
        reasoning=False,
    ), options))
    jev, confidence = retry(lambda: models.choose(context, instructions, options))
    slate = {"paper": paper_id, "index": index, "candidates": candidates,
             "model_ranking": direct, "jev_ranking": jev, "jev_confidence": confidence}
    write_json(path, slate)
    print(f"{paper_id} list {index}: model {direct[0]}, Jev {jev[0]['id']}", flush=True)
    return slate


def measure(training, evaluation, configs, seeds, workers, cache):
    if cache.exists():
        return json.loads(cache.read_text())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            (key, seed): pool.submit(train, training, evaluation, config, seed)
            for key, config in configs.items() for seed in seeds
        }
        rows = {}
        for (key, _), job in jobs.items():
            rows.setdefault(key, []).append(job.result())
    write_json(cache, rows)
    return rows


def average(rows):
    rows = tuple(rows)
    return {metric: mean(row[metric] for row in rows) for metric in METRICS}


def objective(paper, stats, control):
    final = stats["final_accuracy"]
    if paper == "mixup":
        return (final, stats["early_accuracy"])
    eligible = final >= control["final_accuracy"] - FINAL_TOLERANCE
    score = stats["early_accuracy"] if paper == "sgdr" else -stats["nll"]
    return (eligible, score if eligible else final, final)


def pilot_picks(slates, pilot):
    means = {key: average(rows) for key, rows in pilot.items()}
    control = means["{}"]
    choices = []
    for slate in slates:
        candidates = slate["candidates"]
        scores = {
            label: objective(slate["paper"], means[config_key(config)], control)
            for label, config in candidates.items()
        }
        jev = [option["id"] for option in slate["jev_ranking"]]
        model = slate["model_ranking"]
        choices.append({
            **slate,
            "selected": {
                "jev": jev[0],
                "model": model[0],
                "jev_plus_pilot": max(jev[:2], key=scores.get),
                "model_plus_pilot": max(model[:2], key=scores.get),
            },
            "random_pair_picks": [max(pair, key=scores.get) for pair in itertools.combinations(candidates, 2)],
        })
    return choices


def summarize(choices, test):
    means = {key: average(rows) for key, rows in test.items()}
    control = means["{}"]
    per_paper = {}
    for slate in choices:
        paper = slate["paper"]
        candidates = {label: means[config_key(c)] for label, c in slate["candidates"].items()}
        oracle = max(candidates, key=lambda label: objective(paper, candidates[label], control))
        rows = {key: candidates[label] for key, label in slate["selected"].items()}
        rows["random"] = average(candidates.values())
        rows["random_plus_pilot"] = average(candidates[label] for label in slate["random_pair_picks"])
        rows["test_oracle"] = candidates[oracle]
        slate["test_oracle"] = oracle
        slate["test_means"] = rows
        per_paper.setdefault(paper, []).append(rows)
    return {paper: {name: average(row[name] for row in rows) for name in rows[0]}
            for paper, rows in per_paper.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official CIFAR-10 binary archive")
    parser.add_argument("--output", type=Path, required=True, help="Directory for plans and results")
    parser.add_argument("--papers", choices=PAPERS, nargs="+", default=list(PAPERS))
    parser.add_argument("--pools", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--researcher", default=RESEARCHER)
    parser.add_argument("--judge", default=JUDGE)
    args = parser.parse_args()
    if args.pools < 1 or args.workers < 1 or len(set(args.papers)) != len(args.papers):
        parser.error("Use positive pool and worker counts and select each paper once")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key.startswith("sk-or-"):
        parser.error("Set OPENROUTER_API_KEY first")
    if not args.archive.is_file():
        parser.error("The CIFAR-10 archive was not found")

    args.output.mkdir(parents=True, exist_ok=True)
    setup = {"papers": args.papers, "pools": args.pools, "researcher": args.researcher,
             "judge": args.judge, "archive": str(args.archive.resolve()),
             "pilot_seeds": list(PILOT_SEEDS), "test_seeds": list(TEST_SEEDS)}
    setup_path = args.output / "setup.json"
    if setup_path.exists() and json.loads(setup_path.read_text()) != setup:
        parser.error("Existing output belongs to a different benchmark setup")
    write_json(setup_path, setup)

    models = OpenRouter(api_key, args.researcher, args.judge)
    jobs = [(paper, index) for paper in args.papers for index in range(1, args.pools + 1)]
    slates, errors = [], []
    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
        requests = {pool.submit(prepare_slate, models, paper, index, args.output): (paper, index)
                    for paper, index in jobs}
        for future in as_completed(requests):
            try:
                slates.append(future.result())
            except ValueError as error:
                errors.append(f"{requests[future]}: {error}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    slates.sort(key=lambda slate: (slate["paper"], slate["index"]))
    configs = {"{}": {}}
    for slate in slates:
        configs.update((config_key(config), config) for config in slate["candidates"].values())

    training, validation, test = load_dataset(args.archive)
    print(f"Pilot training on {len(configs)} distinct configurations", flush=True)
    pilot = measure(training, validation, configs, PILOT_SEEDS, args.workers, args.output / "pilot.json")
    choices = pilot_picks(slates, pilot)
    write_json(args.output / "locked-picks.json", choices)
    print("Picks locked. Training on fresh seeds for held-out scoring.", flush=True)
    held_out = measure(training, test, configs, TEST_SEEDS, args.workers, args.output / "test.json")
    report = {
        "setup": setup, "configurations": len(configs), "training_runs": len(configs) * (len(PILOT_SEEDS) + len(TEST_SEEDS)),
        "control": average(held_out["{}"]), "paper_means": summarize(choices, held_out), "slates": choices,
    }
    write_json(args.output / "results.json", report)
    print(json.dumps(report["paper_means"], indent=2))


if __name__ == "__main__":
    main()
