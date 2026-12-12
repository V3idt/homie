<img src="assets/icon.svg" width="64" height="64" alt="">

# taste

Taste tests whether Jev helps a model solve research problems.

- **Direct** → give the model the paper's problem → score its solution.
- **Hunch** → give the same model the problem → model lists routes → Jev picks
  one → model follows it → train and measure → repeat with the result.

## Setup

Use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENROUTER_API_KEY` in your shell to run an experiment.
[OpenRouter API keys](https://openrouter.ai/settings/keys)

## Run the comparison

Download the CIFAR-10 binary archive.
[CIFAR-10 download](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python3 loop_benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/loop --papers sgdr --trials 1
```

Both final answers get scored on the same test data. Find the scores and winner
for each run in `.artifacts/loop/results.json`. The output folder also keeps
the routes, Jev scores, model answers, and training scores.
`--rounds` sets how many routes Hunch tries. The default is two, with up to four
training settings per route.

## Text-only demo

```sh
python3 hunch.py examples/training-schedules.txt --steps 3 > run.jsonl
```

The sample restates the training problem from SGDR.
For another paper, pass a text file with its problem, constraints and success
criteria. Omit the published solution if you want to see what the model proposes
from the problem alone. A model may already know the paper. [SGDR paper](https://arxiv.org/abs/1608.03983)

Each JSON line records the start, a decision with the full ranking, the work done
on the winning route, or the final conclusion. `--steps` caps the number of routes
taken. The researcher finishes the last selected route before it concludes, and
can finish early if the work answers the question or reaches a blocker.

Jev's Choice probabilities express relative preference within the current list.
An option with `0.72` has 72% of the model's probability mass for that choice. Use
that number to pick the route. The separate `confidence` measures how concentrated
the distribution is. Estimating real-world success would require calibration against
observed outcomes. With a single route, the script records `only_route` and assigns
it `1.0` by definition. [TypeSafe Choice docs](https://docs.typesafe.ai/primitives/choice)

The researcher works in text. It can derive a method or design a test. The
conclusion records `experiments_run: 0`. Use the proposed test to measure results.

Use `--researcher` for another OpenRouter chat model with structured JSON output
or `--judge` for another OpenRouter decision model that returns Choice probabilities.
[OpenRouter Decisions API](https://openrouter.ai/docs/guides/features/decisions)

## Compare choices with training results

`benchmark.py` runs small, paper-derived CIFAR-10 tasks. It tests learning-rate
schedules, mixup settings, and label smoothing settings. Each task uses a small
residual MLP with 256 optimizer updates. [SGDR](https://arxiv.org/abs/1608.03983) ·
[Mixup](https://arxiv.org/abs/1710.09412) ·
[Inception v3, section 7](https://arxiv.org/abs/1512.00567)

```sh
python3 benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/benchmark
```

For each paper, the researcher generates four lists of three configurations.
Jev and the researcher rank the same shuffled lists, including every numeric
setting. The default researcher is the free Nemotron 3.5 Super VL endpoint.
Jev calls are billed separately.

The benchmark records each ranker's first choice. It also runs both of each
ranker's top two choices on validation data and keeps the better one under the
paper's objective. It locks all choices, then scores them on the separate test
split with fresh training seeds. A random pick and a random pair with the same
validation budget provide comparison points.

`results.json` holds the scores and choices. `pilot.json` and `test.json` hold
the per-seed measurements. Resume with the same output directory and settings to
reuse completed lists and training phases. Use a new directory for a new experiment. `--papers`
accepts `sgdr`, `mixup`, or `label-smoothing`.

## Run the tests

The tests use local data and mock model replies.

```sh
python3 -W error -m unittest discover -v
```
