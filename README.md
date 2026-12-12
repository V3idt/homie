<img src="assets/icon.svg" width="64" height="64" alt="">

# taste

build rsi at home

First experiment → see if Jev helps a model solve research problems.

## How it works

- **Direct** → give the model the problem → model submits one solution → score it.
- **Hunch** → give the same model the problem → model lists routes → Jev ranks
  them → model tries the top route → measure what happened → give the model
  that result and ask for routes again.

Jev gives each route a score from 0 to 1. A score of 0.72 means the route got 72%
of Jev's choice probability for that list. To estimate how often a score of 0.72
leads to success, we'd need to check it against real outcomes.
[Choice docs](https://docs.typesafe.ai/primitives/choice)

## Results so far

### Research benchmark

We ran 8 pairs across Fashion-MNIST, Battle of the Sexes, Colonel Blotto, and
Prisoner's Dilemma. Both methods used `nvidia/nemotron-3.5-super-vl-20261015`.
Hunch used `typesafe/jev-1.14` to rank routes. [MLGym](https://github.com/facebookresearch/MLGym)

| Comparison | Hunch wins | Direct wins | Ties | Both failed |
| --- | ---: | ---: | ---: | ---: |
| Hunch 2 rounds vs Direct 1 try | 4 | 1 | 2 | 1 |
| Hunch 2 rounds vs Direct 2 tries | 3 | 2 | 1 | 2 |

With two tries, each method picked its answer using validation scores. Both picks
then faced fresh tests. A failure means the picked answer produced no test score.

The MLGym runner and raw logs live in the local experiment workspace.

### Problems from papers

Both methods used `nvidia/nemotron-3.5-super-vl:free`. Direct submitted one
answer. Hunch took two rounds with Jev 1.14 and tried up to four settings per round.

| Paper task | Hunch wins | Direct wins | Ties | Final accuracy change vs Direct |
| --- | ---: | ---: | ---: | ---: |
| SGDR | 6 | 2 | 1 | −0.02 percentage points |
| Mixup | 8 | 0 | 0 | +1.42 percentage points |
| Label smoothing | 3 | 2 | 3 | +0.04 percentage points |

Each task has its own win rule. SGDR rewards early accuracy. Label smoothing
rewards better probability predictions [lower log loss]. Both also set a minimum
final accuracy. Mixup scores final accuracy first.
[SGDR](https://arxiv.org/abs/1608.03983) ·
[Mixup](https://arxiv.org/abs/1710.09412) ·
[Label smoothing](https://arxiv.org/abs/1512.00567)

## Run the paper comparison

Use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENROUTER_API_KEY` in your shell. Download the CIFAR-10 binary archive and
put it in the repo folder.
[OpenRouter API keys](https://openrouter.ai/settings/keys) ·
[CIFAR-10 download](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python loop_benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/paper-comparison --trials 1
```

The command runs all three tasks. Use `--papers sgdr` for just SGDR or
`--rounds` to set how many routes Hunch follows. Use `--researcher` and
`--judge` to change models.

Read `.artifacts/paper-comparison/results.json` for the scores and winner for each pair.
The folder also saves routes, Jev scores, and training results. Rerun with the same
settings and output folder to resume, or use a new folder for a fresh run.

## Try the other scripts

- [`hunch.py`](hunch.py) shows the route loop in text. Pass a file with the
  problem and what counts as a solution. The demo logs decisions without running
  the proposed experiments.

  ```sh
  python hunch.py examples/training-schedules.txt --steps 3
  ```

- [`benchmark.py`](benchmark.py) checks whether Jev picks better settings
  from the same list. The output includes each ranker's first pick, the best of
  each ranker's top two after training, and random picks for comparison.

  ```sh
  python benchmark.py --archive cifar-10-binary.tar.gz --output .artifacts/benchmark
  ```

## Run the tests

Tests use mock model replies and run without an API key.

```sh
python -W error -m unittest discover -v
```
