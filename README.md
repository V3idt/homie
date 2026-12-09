<img src="assets/icon.svg" width="64" height="64" alt="">

# hunch

A small experiment in working through a research paper's problem with two models.
GPT-4.1 Mini proposes the next routes. Jev ranks the whole list. The researcher
works through the top route and proposes fresh routes from what it found.

## Run it

Use Python 3 and set `OPENROUTER_API_KEY` in your shell. Both models use that key.
[OpenRouter API keys](https://openrouter.ai/settings/keys)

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
