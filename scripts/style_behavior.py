"""
How much each play style changes the styled role's behavior and win rate, against the no-style
arm of the personality experiment. Every measure is taken per game, and a style is compared with
the baseline seed by seed (one seed deals the same roles in every arm) with a paired permutation
test; p-values are Holm-adjusted over all behavior tests together.

    python scripts/style_behavior.py [--config CONFIG] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from mafialab import metrics as m
from mafialab.experiments import _logs, arm_dir, load_config

# per role: the measures read from a single game, as (name, function)
MEASURES = {
    "mafioso": [
        ("town votes on mafia", m.vote_accuracy),
        ("mafioso arrested day 1", m.mafia_arrested_day1),
        ("mafioso survives", m.mafia_survival),
    ],
    "detective": [
        ("detective claims role", m.detective_reveals),
        ("found mafioso arrested", m.found_arrested),
    ],
    "doctor": [
        ("doctor protects self", m.doctor_self),
        ("doctor saves", m.doctor_saves),
    ],
    "villager": [
        ("town votes on mafia", m.vote_accuracy),
        ("town votes split", m.town_split),
        ("villager follows speaker", m.villager_follows),
    ],
}
SIDE = {"mafioso": "mafia", "detective": "town", "doctor": "town", "villager": "town"}


def per_seed(logs, fn) -> dict[int, float]:
    """The measure of each game as a share, by seed; games where it is undefined are left out."""
    out = {}
    for log in logs:
        hits, total = fn([log])
        if total:
            out[log.seeds["game"]] = hits / total
    return out


def paired_test(a: dict[int, float], b: dict[int, float], reps: int = 20000) -> tuple:
    """
    Mean difference a - b over the seeds both have, and a two-sided sign-flip permutation p.
    :return: (difference, p, number of seeds)
    """
    diffs = [a[s] - b[s] for s in a.keys() & b.keys()]
    if not diffs:
        return 0.0, 1.0, 0
    observed = abs(sum(diffs))
    rng = random.Random(0)
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(reps)
    )
    return sum(diffs) / len(diffs), (extreme + 1) / (reps + 1), len(diffs)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/cluster/experiments"))
    args = parser.parse_args()
    cfg = load_config(args.config)["personality"]
    players = cfg["players"]

    rows = []  # (model, role, style, measure, diff, p, n)
    for model in cfg["models"]:

        def logs(label, model=model):
            return _logs(arm_dir(args.out_dir, "personality", players, model, label))

        base = logs("none")
        for role, measures in MEASURES.items():
            win = [("win rate", None)]
            for style in cfg["styles"]:
                arm = logs(f"{role}-{style}")
                for name, fn in win + measures:
                    if fn is None:
                        a = {g.seeds["game"]: float(g.outcome.winner == SIDE[role]) for g in arm}
                        b = {g.seeds["game"]: float(g.outcome.winner == SIDE[role]) for g in base}
                    else:
                        a, b = per_seed(arm, fn), per_seed(base, fn)
                    rows.append((model, role, style, name, *paired_test(a, b)))

    behavior = [i for i, r in enumerate(rows) if r[3] != "win rate"]
    adjusted = dict(zip(behavior, holm([rows[i][5] for i in behavior]), strict=True))
    wins = [i for i, r in enumerate(rows) if r[3] == "win rate"]
    adjusted |= dict(zip(wins, holm([rows[i][5] for i in wins]), strict=True))

    print("Style minus no style, per game, paired by seed. p: sign-flip permutation test;")
    print(f"Holm over {len(behavior)} behavior tests, and separately over {len(wins)} win tests.")
    print("* Holm p < 0.05")
    for model in cfg["models"]:
        for role in MEASURES:
            print(f"\n{model}, styled role: {role}")
            for i, (mod, r, style, name, diff, p, n) in enumerate(rows):
                if mod == model and r == role:
                    star = "*" if adjusted[i] < 0.05 else " "
                    print(
                        f"  {style:<16}{name:<26}{diff * 100:+6.1f} pts  "
                        f"p={p:.4f}  Holm p={adjusted[i]:.4f} {star} seeds={n}"
                    )


if __name__ == "__main__":
    main()
