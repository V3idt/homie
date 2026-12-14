# nanotaste agent guide

nanotaste tests whether Jev helps a model solve research problems. The main comparison uses one model for both arms. Direct submits a solution. nanotaste proposes routes, asks Jev to pick one, tries it, and uses the measured result to suggest the next routes.

## Setup and checks

Run commands from the repo root. Use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -W error -m unittest discover -v
```

Tests use mock replies and run without an API key. For live model calls, set `OPENROUTER_API_KEY` in the shell. For the training benchmarks, put the official CIFAR-10 binary archive in the repo root. [OpenRouter keys](https://openrouter.ai/settings/keys) · [CIFAR-10 binary download](https://www.cs.toronto.edu/~kriz/cifar.html)

## Run the experiments

### Compare Direct and nanotaste

```sh
python loop_benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/paper-comparison --trials 1
```

The command covers all three paper tasks. Pass `--papers sgdr` to run one task or `--rounds` to change the number of nanotaste rounds (default 2). The researcher defaults to `nvidia/nemotron-3.5-super-vl:free` and the judge to `typesafe/jev-1.14`. Override them with `--researcher` and `--judge`.

- **Direct** → solve the paper problem → return one configuration.
- **nanotaste** → propose routes → Jev ranks them → follow the top route → train and score up to four configurations on validation data → give the measured results to the next round.

The exact prompts live in [`loop_benchmark.py`](loop_benchmark.py). [`test_loop_benchmark.py`](test_loop_benchmark.py) verifies their wording and call order. The benchmark uses the best validation configuration from nanotaste's final round. It locks both picks before test scoring.

`results.json` has the test scores and winner for each pair. `locked-picks.json` stores the chosen configurations. The per-trial folders store routes, rankings, and validation measurements. Reuse the same output folder and settings to resume. Use a fresh folder when changing settings.

### Compare rankers on the same options

```sh
python benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/benchmark
```

[`benchmark.py`](benchmark.py) gives Jev and the researcher the same pools of three candidate configurations. It tests each ranker's first pick, the better of each ranker's top two on validation data, and random picks. It uses the same default models as the Direct vs nanotaste comparison. Read `results.json` for the comparison and `pilot.json` and `test.json` for measurements.

### Trace the route loop in text

```sh
python homie.py examples/training-schedules.txt --steps 3
```

Pass a text file with a paper problem and success criteria. [`homie.py`](homie.py) emits one JSON object per event. This demo proposes and discusses experiments in text. The training benchmarks execute the proposed configurations. The demo defaults to `openai/gpt-4.1-mini` and `typesafe/jev-1.14`.

Jev's scores are choice probabilities across the routes it sees. A score of 0.72 means the route got 72% of the probability mass in that list. Estimating the chance of success requires checking those scores against observed outcomes. [Choice docs](https://docs.typesafe.ai/primitives/choice)

## Scoring and saved results

### Paper tasks

[`cifar_benchmark.py`](cifar_benchmark.py) trains the same small residual classifier on 10,000 CIFAR-10 images for every configuration. Training uses 256 optimizer updates. Both arms use validation seeds `1421, 1422` and test seeds `1521, 1522, 1523`.

- [SGDR](https://arxiv.org/abs/1608.03983) rewards mean accuracy at updates 64 and 128.
- [Mixup](https://arxiv.org/abs/1710.09412) rewards final accuracy, with early accuracy as the tiebreaker.
- [Label smoothing](https://arxiv.org/abs/1512.00567) rewards lower final log loss on clean labels.

For SGDR and label smoothing, a configuration qualifies if final accuracy is within 0.5 percentage points of the control or higher. If neither configuration qualifies, higher final accuracy wins. The scoring function is `objective` in [`benchmark.py`](benchmark.py).

The README's paper chart shows the saved runs with `nvidia/nemotron-3.5-super-vl:free` and `typesafe/jev-1.14`. Direct gave one answer. nanotaste ran two rounds. The accuracy column is nanotaste minus Direct in percentage points.

| Paper task | nanotaste wins | Direct wins | Ties | Final accuracy change |
| --- | ---: | ---: | ---: | ---: |
| SGDR | 6 | 2 | 1 | −0.02 |
| Mixup | 8 | 0 | 0 | +1.42 |
| Label smoothing | 3 | 2 | 3 | +0.04 |

### MLGym

The README's MLGym chart shows eight comparisons across Fashion-MNIST, Battle of the Sexes, Colonel Blotto, and Prisoner's Dilemma. Both arms used `nvidia/nemotron-3.5-super-vl-20261015`. nanotaste used `typesafe/jev-1.14` and ran two rounds. Where an arm had two tries, its validation scores selected the answer for fresh test runs. A failure means the selected answer produced no test score.

| Comparison | nanotaste wins | Direct wins | Ties | Both failed |
| --- | ---: | ---: | ---: | ---: |
| nanotaste two rounds vs Direct one try | 4 | 1 | 2 | 1 |
| nanotaste two rounds vs Direct two tries | 3 | 2 | 1 | 2 |

The MLGym runner and raw logs live in the local experiment workspace. This repository can rerun the CIFAR-10 comparisons. [MLGym benchmark](https://github.com/facebookresearch/MLGym)
