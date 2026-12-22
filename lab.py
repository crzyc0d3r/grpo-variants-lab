"""Replay six small experiments and export their values for offline inspection."""

import argparse
import json
import math
from pathlib import Path

import torch

from policy import DTYPE, METHODS, advantages, objective, refill, train


def slopes(method, probabilities, old, signal, lengths, budget=8):
    """Differentiate J with respect to the selected tokens' log probabilities."""
    now = torch.tensor([probabilities], dtype=DTYPE).log().requires_grad_()
    before = torch.tensor([old], dtype=DTYPE).log()
    valid = torch.arange(now.shape[-1]) < torch.tensor(lengths).view(1, -1, 1)
    value = objective(method, now, before, valid, torch.tensor([signal], dtype=DTYPE),
                      budget=budget)
    return torch.autograd.grad(value, now)[0][0].tolist()


def case(label, labels, left, right, note, **details):
    return dict(label=label, labels=labels, left=left, right=right, note=note, **details)


def baseline(uniform):
    labels = ["Paris"] * 4 if uniform else ["Paris", "Lyon", "Paris", "Rome"]
    scores = [int(x == "Paris") for x in labels]
    values = advantages("GRPO", torch.tensor(scores).view(1, 4, 1))[0].tolist()
    return case("All correct" if uniform else "Mixed replies", labels, scores, values,
                f"The group mean is {sum(scores) / 4:g}. " +
                ("Every reply matches the mean, so the reward supplies no gradient."
                 if uniform else "Both Paris replies gain one standard deviation. The two misses lose one."),
                group_mean=sum(scores) / 4)


def length_case(budget):
    labels = ["Paris", "Try Lyon", "Paris", "It could be Lyon"]
    lengths = [len(label.split()) for label in labels]
    probs = [[0.4] * max(lengths)] * 4
    rewards = torch.tensor([1, 0, 1, 0]).view(1, 4, 1)
    def gradients(method):
        signal = advantages(method, rewards)[0].tolist()
        rows = slopes(method, probs, probs, signal, lengths, budget)
        # Undo the shared factor 1/4 so the bars show each reply's contribution.
        return [row[0] * len(rows) for row in rows]
    return case(f"{budget} tokens", labels, gradients("GRPO"), gradients("Dr. GRPO"),
                f"GRPO halves the per-token penalty from 0.5 to 0.25. "
                f"Dr. GRPO centers the reward and divides by {budget}, "
                f"so both penalties are {0.5 / budget:g}.", lengths=lengths,
                budget=budget, grpo_token_weights=[1 / n for n in lengths],
                fixed_token_weights=[1 / budget] * 4)


def sampling(target):
    scores = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0], [1, 1, 0, 1]])
    labels = ["France", "Spain", "Italy", "Peru"]
    chosen = refill(scores, target)
    end = 3 if target == 1 else 4
    rates = scores[:end].to(DTYPE).mean(-1).tolist()
    return case("First draw" if target == 1 else "Refill batch", labels[:end], rates,
                [x if i in chosen else 0 for i, x in enumerate(rates)],
                "Only Spain has mixed results among the first twelve replies. " +
                ("Draw another group to reach two useful prompts." if target == 1 else
                 "Peru adds a second mixed group. Eight of sixteen replies enter training."),
                kept=[labels[i] for i in chosen], outcomes=scores[:end].tolist())


def sequence(last):
    ratios = [0.5, 1.0, last]
    probs = [[0.4 * x for x in ratios]]
    def compare(method):
        return slopes(method, probs, [[0.4] * 3], [1], [3])[0]
    mean = math.prod(ratios) ** (1 / 3)
    return case(f"Last ratio {last:g}", ["It", "is", "Paris"], compare("GRPO"), compare("GSPO"),
                f"Ratios of 0.5, 1 and {last:g} give a geometric mean of {mean:.3f}. " +
                ("The last token hits the GRPO upper cap. GSPO still rewards every token."
                 if last > 1.2 else "With positive advantage, the low first ratio still contributes."),
                ratios=ratios, geometric_mean=mean)


def clipped(cents):
    probability = cents / 100
    ratio = probability / 0.4
    def compare(method):
        return slopes(method, [[probability]], [[0.4]], [1], [1])[0]
    return case(f"{probability:.2f}", ["Paris"], compare("GRPO"), compare("CISPO"),
                f"The ratio is {ratio:.3f}. " +
                ("GRPO stops at the upper cap. CISPO still sends a gradient of 1.2."
                 if cents > 48 else
                 "GRPO uses the live ratio. CISPO holds its clipped weight constant during differentiation."),
                current=probability, original=0.4, ratio=ratio)


def city_rewards(reply):
    """Score the city and the required one-string JSON array independently."""
    try:
        parsed = json.loads(reply)
    except json.JSONDecodeError:
        parsed = None
    formatted = isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], str)
    return [int((parsed[0] if formatted else reply) == "Paris"), int(formatted)]


def multiple(swap):
    labels = ["Paris", '["Lyon"]', "Paris" if swap else '["Rome"]', "Nice"]
    rewards = torch.tensor([[city_rewards(reply) for reply in labels]])
    def compare(method):
        return advantages(method, rewards)[0].tolist()
    return case("Rare format" if swap else "Rare city", labels, compare("GRPO"), compare("GDPO"),
                "Three replies tie on total points. GDPO gives more weight to " +
                ("the single correctly formatted array." if swap else "the only correct city."),
                channels=rewards[0].tolist())


def experiments():
    return {
        "GRPO": [baseline(False), baseline(True)],
        "Dr. GRPO": [length_case(n) for n in (8, 4, 16)],
        "DAPO": [sampling(2), sampling(1)],
        "GSPO": [sequence(x) for x in (2, 1)],
        "CISPO": [clipped(n) for n in range(20, 81)],
        "GDPO": [multiple(False), multiple(True)],
    }


def render(report):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf-8")
    payload = json.dumps(report, allow_nan=False).replace("<", "\\u003c")
    return template.replace("/*REPORT*/", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Output path for a self-contained explorer")
    parser.add_argument("--json", type=Path, help="Output path for all chart data")
    args = parser.parse_args()
    if args.json and args.html and args.json.resolve() == args.html.resolve():
        parser.error("Choose separate HTML and JSON files")
    report = dict(cases=experiments(), training={m: train(m)._asdict() for m in METHODS})
    for path, data in [(args.html, render(report)), (args.json, json.dumps(report, indent=2, allow_nan=False))]:
        if path:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(data, encoding="utf-8")
    for method, scenarios in report["cases"].items():
        initial = scenarios[30 if method == "CISPO" else 0]
        print(f"{method:9} {initial['note']}")
        trace = report["training"][method]
        print(f"          P(Paris) {trace['paris'][0]:.1%} -> {trace['paris'][-1]:.1%}"
              f" across {trace['groups_used']} groups from {trace['groups_drawn']} draws")


if __name__ == "__main__":
    main()
