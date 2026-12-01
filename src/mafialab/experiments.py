from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from mafialab import paths
from mafialab.game.log import GameLog, load_game
from mafialab.game.prompts import STYLES, composition
from mafialab.llm.registry import ModelsConfig
from mafialab.tournament import Job, play_jobs, posterior

EXPERIMENTS = ("personality", "chat")
Arm = tuple[str, str, dict[str, Any]]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else paths.configs_dir() / "experiments.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def arms(name: str, cfg: dict[str, Any]) -> list[Arm]:
    """
    The arms of one experiment: (model alias, arm label, extra play_game keyword arguments).
    :param name: One of EXPERIMENTS; anything else raises ValueError.
    :param cfg: The whole experiments config. Unknown play styles raise ValueError.
    """
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}, expected one of {EXPERIMENTS}")
    c = cfg[name]
    out: list[Arm] = []
    if name == "chat":
        for m in c["models"]:
            out += [(m, "chat", {}), (m, "no-chat", {"mafia_chat": False})]
        return out
    if unknown := [s for s in c["styles"] if s not in STYLES]:
        raise ValueError(f"unknown styles {unknown}, expected some of {STYLES}")
    for m in c["models"]:
        out.append((m, "none", {}))
        for role in composition(c["players"]):
            out += [(m, f"{role}-{s}", {"personalities": {role: s}}) for s in c["styles"]]
    return out


def arm_dir(out_dir: str | Path, name: str, players: int, model: str, label: str) -> Path:
    return Path(out_dir) / name / f"players-{players}" / f"{model}__{label}"


def run(
    name: str,
    cfg: dict[str, Any],
    out_dir: str | Path,
    *,
    games: int | None = None,
    workers: int = 1,
    config: ModelsConfig | None = None,
    echo: Callable[[str], None] = print,
    progress: Callable[[str], None] | None = None,
) -> int:
    """
    Play every arm of an experiment, every seat on the arm's model, seeds 1 to games. Games
    already saved are skipped.
    :return: Number of games played.
    """
    all_arms = arms(name, cfg)
    players = cfg[name]["players"]
    games = games if games is not None else cfg[name]["games"]
    jobs: list[Job] = []
    # models outermost so Ollama doesn't reload between games, seeds before arms so an early
    # stop leaves every arm with about the same number of games
    for model in dict.fromkeys(m for m, _, _ in all_arms):
        aliases = dict.fromkeys(composition(players), model)
        for s in range(1, games + 1):
            for m, label, kwargs in all_arms:
                if m == model:
                    folder = arm_dir(out_dir, name, players, model, label)
                    jobs.append((folder / f"seed-{s:04d}.json", s, aliases, kwargs))
    return play_jobs(
        jobs, out_dir, players=players, workers=workers, config=config, echo=echo, progress=progress
    )


def _logs(folder: Path) -> list[GameLog]:
    return [load_game(p) for p in sorted(folder.glob("seed-*.json"))]


def wins(
    out_dir: str | Path, name: str, players: int, model: str, label: str, side: str
) -> tuple[int, int]:
    """
    :param side: "mafia" or "town".
    :return: (games the side won, games saved) for one arm.
    """
    logs = _logs(arm_dir(out_dir, name, players, model, label))
    return sum(log.outcome.winner == side for log in logs), len(logs)


def paired(
    out_dir: str | Path, name: str, players: int, model: str, label: str, base: str, side: str
) -> tuple[int, int]:
    """
    Compare two arms game by game. Arms of one model share their seeds, and a seed deals the same
    roles in every arm, so the games of one seed differ only in the arm's setting.
    :param side: "mafia" or "town".
    :return: (seeds the side won only in label, seeds it won only in base), over the seeds both
        arms have.
    """

    def won(lab: str) -> dict[int, bool]:
        return {
            log.seeds["game"]: log.outcome.winner == side
            for log in _logs(arm_dir(out_dir, name, players, model, lab))
        }

    a, b = won(label), won(base)
    seeds = a.keys() & b.keys()
    return sum(a[s] and not b[s] for s in seeds), sum(b[s] and not a[s] for s in seeds)


def sign_test(a: int, b: int) -> float:
    """
    Exact two-sided sign test (McNemar's test) on the two counts of discordant seeds: how likely
    a split at least this uneven is if both arms win equally often.
    """
    n = a + b
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _paired_cell(a: int, b: int) -> str:
    return f"{a}:{b} p={sign_test(a, b):.2f}"


def split_rate(out_dir: str | Path, players: int, model: str, label: str) -> tuple[int, int]:
    """
    How often the mafia disagreed on the kill in one arm of the chat experiment. Nights where a
    pick was a random fallback are left out, since that pick was not a choice.
    :return: (nights where the kill picks differed, nights with 2 or more kill picks, none of
        them a fallback).
    """
    split = total = 0
    for log in _logs(arm_dir(out_dir, "chat", players, model, label)):
        picks: dict[int, list[Any]] = {}
        for a in log.night_actions:
            if a.action == "kill":
                picks.setdefault(a.night, []).append(a)
        for night in picks.values():
            if len(night) >= 2 and not any(a.fallback for a in night):
                total += 1
                split += len({a.target for a in night}) > 1
    return split, total


def _cell(w: int, n: int, base: tuple[int, int] | None = None) -> str:
    if not n:
        return "-"
    p, sd = posterior(w, n)
    out = f"{w}/{n} {p:.0%}±{sd * 100:.0f}"
    if base and base[1]:
        bp, bsd = posterior(*base)
        out += f" Δ{(p - bp) * 100:+.0f}±{((sd**2 + bsd**2) ** 0.5) * 100:.0f}"
    return out


def summary(name: str, cfg: dict[str, Any], out_dir: str | Path) -> str:
    """
    The tables of one experiment as text, one block per model.
    :param name: One of EXPERIMENTS.
    :param cfg: The whole experiments config.
    :param out_dir: Where run() saved the logs.
    """
    arms(name, cfg)
    c = cfg[name]
    n = c["players"]
    lines = [
        "Cells: wins/games, posterior win rate ± sd. Δ: difference to the baseline in points ± sd.",
        "Paired a:b: seeds the side won only in this arm : only in the baseline (same seeds deal",
        "the same roles), p: exact two-sided sign test.",
    ]
    if name == "chat":
        total = {"chat": [0, 0], "no-chat": [0, 0], "paired": [0, 0]}
        for m in c["models"]:
            lines += ["", f"Mafia chat, {m}: mafia wins"]
            lines.append(f"{'':<9}{'mafia wins':<26}{'split nights':<14}paired")
            base = wins(out_dir, name, n, m, "chat", "mafia")
            for label in ("chat", "no-chat"):
                w = wins(out_dir, name, n, m, label, "mafia")
                total[label] = [x + y for x, y in zip(total[label], w, strict=True)]
                s, t = split_rate(out_dir, n, m, label)
                cell = _cell(*w, base if label == "no-chat" else None)
                pair = ""
                if label == "no-chat":
                    ab = paired(out_dir, name, n, m, label, "chat", "mafia")
                    total["paired"] = [x + y for x, y in zip(total["paired"], ab, strict=True)]
                    pair = _paired_cell(*ab)
                lines.append(f"{label:<9}{cell:<26}{f'{s}/{t}' if t else '-':<14}{pair}")
        if len(c["models"]) > 1:
            lines += ["", "Mafia chat, all models: mafia wins", f"{'':<9}{'mafia wins':<26}paired"]
            lines.append(f"{'chat':<9}{_cell(*total['chat'])}")
            pooled = _cell(*total["no-chat"], tuple(total["chat"]))
            lines.append(f"{'no-chat':<9}{pooled:<26}{_paired_cell(*total['paired'])}")
        return "\n".join(lines).rstrip()
    styles = c["styles"]
    roles = list(composition(n))
    for m in c["models"]:
        lines += ["", f"Personality, {m}: win rate of the styled role's side (rows: style)"]
        lines.append(f"{'':<16}" + "".join(f"{r:<24}" for r in roles))
        base = {r: wins(out_dir, name, n, m, "none", _side(r)) for r in roles}
        got = {
            (s, r): wins(out_dir, name, n, m, f"{r}-{s}", _side(r)) for s in styles for r in roles
        }
        lines.append(f"{'none':<16}" + "".join(f"{_cell(*base[r]):<24}" for r in roles))
        for s in styles:
            lines.append(f"{s:<16}" + "".join(f"{_cell(*got[s, r], base[r]):<24}" for r in roles))
        pooled = {r: [sum(got[s, r][i] for s in styles) for i in (0, 1)] for r in roles}
        lines.append(
            f"{'any style':<16}" + "".join(f"{_cell(*pooled[r], base[r]):<24}" for r in roles)
        )
        # only arms with games and a baseline count as tests
        pairs = {
            (s, r): paired(out_dir, name, n, m, f"{r}-{s}", "none", _side(r))
            for s in styles
            for r in roles
            if got[s, r][1] and base[r][1]
        }
        lines += ["", f"Personality, {m}: paired against none (rows: style)"]
        lines.append(f"{'':<16}" + "".join(f"{r:<16}" for r in roles))
        for s in styles:
            cells = [_paired_cell(*pairs[s, r]) if (s, r) in pairs else "-" for r in roles]
            lines.append(f"{s:<16}" + "".join(f"{x:<16}" for x in cells))
        adjusted = dict(zip(pairs, holm([sign_test(*ab) for ab in pairs.values()]), strict=True))
        lines += ["", f"Best style per role (a screen over {len(pairs)} tests; Holm-adjusted p)"]
        for r in roles:
            best = max(styles, key=lambda s: got[s, r][0] / got[s, r][1] if got[s, r][1] else -1)
            w, g = got[best, r]
            if (best, r) in pairs:
                ab = pairs[best, r]
                lines.append(
                    f"{r:<11}{best:<16}{w}/{g} against {base[r][0]}/{base[r][1]}, "
                    f"{_paired_cell(*ab)}, Holm p={adjusted[best, r]:.2f}"
                )
    return "\n".join(lines).rstrip()


def _side(role: str) -> str:
    return "mafia" if role == "mafioso" else "town"


def holm(ps: list[float]) -> list[float]:
    """
    Holm's step-down adjustment of p-values for testing several hypotheses at once, in the
    order given.
    """
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out = [0.0] * len(ps)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out
