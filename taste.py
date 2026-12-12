import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OPENROUTER = "https://openrouter.ai/api"
RESEARCHER_PROMPT = """You are working on the research problem in the user message.
The user message is JSON containing the problem, completed steps, the selected route
for this turn, and the number of decisions left.

This is a text-only research session. You have no code execution, datasets, or
browsing. An experiment has zero measured results unless the problem supplies
observations. Treat predictions as hypotheses. Never report invented measurements,
statistical significance, or completed training runs, even as illustrative data.

If selected_route is a string, follow that route only and put the concrete work
in work. If it calls for running an experiment, write the protocol and state that
the experiment is pending. On the first turn, leave work empty and propose routes.

At each decision, list every materially distinct, plausible route you can advance
in text (up to 255). Name the deliverable and what it would establish. For example,
propose designing a benchmark, deriving an equation, or drafting pseudocode.
Describe each route in enough detail for a judge to compare the options. Include
relevant settings or assumptions rather than returning a name alone.
Leave conclusion empty while proposing routes. If the question is answered, you
are blocked, or decisions_left is zero, finish the selected work, leave routes
empty, and summarize the result and the empirical checks still pending.
"""
RESEARCHER_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "research_turn",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "work": {"type": "string"},
                "routes": {"type": "array", "items": {"type": "string"}},
                "conclusion": {"type": "string"},
            },
            "required": ["work", "routes", "conclusion"],
            "additionalProperties": False,
        },
    },
}


class OpenRouter:
    def __init__(self, api_key, researcher, judge):
        self.api_key = api_key
        self.researcher = researcher
        self.judge = judge

    def post(self, endpoint, payload):
        request = Request(
            f"{OPENROUTER}/{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urlopen(request, timeout=90) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                raise ValueError(f"OpenRouter {endpoint} returned HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            raise ValueError(f"OpenRouter {endpoint} request failed: {error}") from error

    def research(self, state):
        return self.chat_json(RESEARCHER_PROMPT, state, RESEARCHER_FORMAT)

    def chat_json(self, instructions, state, response_format, *, reasoning=None):
        messages = []
        if instructions:
            messages.append({"role": "system", "content": instructions})
        content = state if isinstance(state, str) else json.dumps(state)
        messages.append({"role": "user", "content": content})
        payload = {
            "model": self.researcher,
            "messages": messages,
            "response_format": response_format,
            "provider": {"require_parameters": True},
            "max_tokens": 3000,
        }
        if reasoning is not None:
            payload["reasoning"] = {"enabled": reasoning}
        response = self.post("v1/chat/completions", payload)
        try:
            return json.loads(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("Researcher did not return a structured turn") from error

    def rank(self, problem, completed_steps, routes):
        options = {f"route_{index}": route for index, route in enumerate(routes, start=1)}
        ranking, confidence = self.choose(
            {"problem": problem, "completed_steps": completed_steps},
            "Which proposed route would make the most useful next step toward "
            "solving the research problem? Favor work the researcher can "
            "complete in text with the given context. The researcher cannot "
            "run code, train models, or gather measurements.",
            options,
        )
        return [
            {"route": options[entry["id"]], "probability": entry["probability"]}
            for entry in ranking
        ], confidence

    def choose(self, state, instructions, options):
        response = self.post("alpha/decisions", {
            "model": self.judge,
            "state": state,
            "questions": {
                "next_route": {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": options,
                },
            },
        })
        try:
            answer = response["answers"]["next_route"]
            probabilities = answer["probabilities"]
            confidence = answer.get("confidence")
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Judge did not return a Choice distribution") from error
        if (
            answer.get("type") != "choice"
            or not isinstance(probabilities, dict)
            or probabilities.keys() != options.keys()
            or not all(is_probability(value) for value in probabilities.values())
            or (confidence is not None and not is_probability(confidence))
        ):
            raise ValueError("Judge returned an invalid Choice distribution")
        ranking = [
            {"id": option, "probability": probabilities[option]}
            for option in options
        ]
        ranking.sort(key=lambda entry: entry["probability"], reverse=True)
        return ranking, confidence


def is_probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def validate_turn(turn, selected_route):
    if not isinstance(turn, dict):
        raise ValueError("Researcher turn must be an object")
    work = turn.get("work")
    routes = turn.get("routes")
    conclusion = turn.get("conclusion")
    if not isinstance(work, str) or bool(work.strip()) != (selected_route is not None):
        raise ValueError("Researcher must provide work only after a route is selected")
    if (
        not isinstance(routes, list)
        or len(routes) > 255
        or not all(isinstance(route, str) and route.strip() for route in routes)
    ):
        raise ValueError("Researcher must return a list of up to 255 nonempty routes")
    if not isinstance(conclusion, str) or bool(conclusion.strip()) == bool(routes):
        raise ValueError("Researcher must return either routes or a conclusion")
    return work.strip(), [route.strip() for route in routes], conclusion.strip()


def run(problem, models, steps):
    completed_steps = []
    selected_route = None
    yield {
        "event": "start",
        "problem": problem,
        "researcher": models.researcher,
        "judge": models.judge,
        "step_budget": steps,
    }
    for decisions_used in range(steps + 1):
        turn = models.research({
            "problem": problem,
            "completed_steps": completed_steps,
            "selected_route": selected_route,
            "decisions_left": steps - decisions_used,
        })
        work, routes, conclusion = validate_turn(turn, selected_route)
        if selected_route is not None:
            completed = {"route": selected_route, "work": work}
            completed_steps.append(completed)
            yield {"event": "work", "step": decisions_used, **completed}

        if conclusion:
            if selected_route is None:
                raise ValueError("Researcher must propose routes on the first turn")
            stop = "step_budget" if decisions_used == steps else "researcher_finished"
            yield {
                "event": "conclusion",
                "stop": stop,
                "experiments_run": 0,
                "text": conclusion,
            }
            return
        if decisions_used == steps:
            raise ValueError("Researcher must conclude when the step budget is spent")

        if len(routes) > 1:
            ranking, confidence = models.rank(problem, completed_steps, routes)
            source = "judge"
        else:
            ranking = [{"route": routes[0], "probability": 1.0}]
            confidence = None
            source = "only_route"
        selected_route = ranking[0]["route"]
        yield {
            "event": "decision",
            "step": decisions_used + 1,
            "source": source,
            "ranking": ranking,
            "confidence": confidence,
            "selected_route": selected_route,
        }


def main():
    parser = argparse.ArgumentParser(description="Work through a paper's research problem with Jev.")
    parser.add_argument("problem", type=Path, help="text file with the paper's problem and constraints")
    parser.add_argument("--steps", type=int, default=3, help="maximum decisions (default: 3)")
    parser.add_argument("--researcher", default="openai/gpt-4.1-mini", help="OpenRouter chat model")
    parser.add_argument("--judge", default="typesafe/jev-1.14", help="OpenRouter Choice model")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        parser.error("set OPENROUTER_API_KEY to run the experiment")
    if not api_key.startswith("sk-or-"):
        parser.error("OPENROUTER_API_KEY must be an OpenRouter key starting with sk-or-")
    try:
        problem = args.problem.read_text(encoding="utf-8").strip()
        if not problem:
            raise ValueError("The problem file is empty")
        models = OpenRouter(api_key, args.researcher, args.judge)
        for event in run(problem, models, args.steps):
            print(json.dumps(event, ensure_ascii=False), flush=True)
    except (OSError, ValueError) as error:
        print(f"taste: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
