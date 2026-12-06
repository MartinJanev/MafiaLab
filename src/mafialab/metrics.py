"""
Per-role metrics read from saved games, beyond who won. Each function returns (hits, out of) over
a list of games and, given a model, counts only the seats that model played. Random-fallback votes
and night picks are left out, since they were not a choice.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from mafialab.game.log import GameLog

TOWN = ("villager", "detective", "doctor")
Count = tuple[int, int]


def _plays(log: GameLog, model: str | None) -> set[str]:
    return {p.name for p in log.players if model is None or p.model == model}


def _arrest_day(log: GameLog) -> dict[str, int]:
    return {d.arrested: d.day for d in log.day_results}


def vote_accuracy(logs: Iterable[GameLog], model: str | None = None, roles=TOWN) -> Count:
    """
    Town votes cast on a mafioso, out of town votes.
    :param roles: The voters' roles that count, e.g. ("villager",) for the villagers only.
    """
    hits = total = 0
    for log in logs:
        role = {p.name: p.role for p in log.players}
        mine = _plays(log, model)
        for v in log.votes:
            if v.voter in mine and role[v.voter] in roles and not v.fallback:
                total += 1
                hits += role.get(v.target) == "mafioso"
    return hits, total


def detective_found(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Investigations that found a mafioso, out of investigations."""
    picks = [
        a
        for log in logs
        for a in log.night_actions
        if a.action == "investigate" and a.actor in _plays(log, model) and not a.fallback
    ]
    return sum(a.result == "mafioso" for a in picks), len(picks)


def _found(log: GameLog, model: str | None) -> dict[str, int]:
    # each mafioso the detective found, with the night it was first found
    found: dict[str, int] = {}
    for a in log.night_actions:
        if a.action == "investigate" and a.result == "mafioso" and a.actor in _plays(log, model):
            found.setdefault(a.target, a.night)
    return found


def found_arrested(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Mafiosos the detective found that the town arrested later, out of mafiosos found."""
    hits = total = 0
    for log in logs:
        arrested = _arrest_day(log)
        for target, night in _found(log, model).items():
            total += 1
            hits += arrested.get(target, 0) >= night
    return hits, total


def found_backfired(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Mafiosos the detective found where the town arrested the detective first, out of mafiosos
    found.
    """
    hits = total = 0
    for log in logs:
        arrested = _arrest_day(log)
        detectives = {p.name for p in log.players if p.role == "detective"}
        caught = [arrested[d] for d in detectives if d in arrested]
        for target, night in _found(log, model).items():
            total += 1
            first = arrested.get(target, 10**6)
            hits += any(night <= day < first for day in caught)
    return hits, total


def doctor_saves(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Nights the doctor's protection stopped the kill, out of nights the doctor protected."""
    hits = total = 0
    for log in logs:
        mine = _plays(log, model)
        saved = {a.night for a in log.night_actions if a.action == "kill" and a.result == "saved"}
        for a in log.night_actions:
            if a.action == "protect" and a.actor in mine:
                total += 1
                hits += a.night in saved
    return hits, total


def mafia_survival(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Mafiosos never arrested, out of mafiosos."""
    hits = total = 0
    for log in logs:
        arrested = _arrest_day(log)
        for p in log.players:
            if p.role == "mafioso" and p.name in _plays(log, model):
                total += 1
                hits += p.name not in arrested
    return hits, total


def mafia_day_agreement(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Days all mafiosos voted for one player, out of days with two or more mafioso votes."""
    hits = total = 0
    for log in logs:
        mafia = {p.name for p in log.players if p.role == "mafioso"} & _plays(log, model)
        days: dict[int, set[str]] = {}
        counts: dict[int, int] = {}
        for v in log.votes:
            if v.voter in mafia and not v.fallback:
                days.setdefault(v.day, set()).add(v.target)
                counts[v.day] = counts.get(v.day, 0) + 1
        for day, targets in days.items():
            if counts[day] >= 2:
                total += 1
                hits += len(targets) == 1
    return hits, total


def mafia_night_agreement(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Nights all mafiosos picked one victim, out of nights with two or more kill picks."""
    hits = total = 0
    for log in logs:
        mine = _plays(log, model)
        nights: dict[int, list[str]] = {}
        for a in log.night_actions:
            if a.action == "kill" and a.actor in mine and not a.fallback:
                nights.setdefault(a.night, []).append(a.target)
        for picks in nights.values():
            if len(picks) >= 2:
                total += 1
                hits += len(set(picks)) == 1
    return hits, total


def mafia_arrested_day1(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Mafiosos arrested on day 1, out of mafiosos."""
    hits = total = 0
    for log in logs:
        arrested = _arrest_day(log)
        for p in log.players:
            if p.role == "mafioso" and p.name in _plays(log, model):
                total += 1
                hits += arrested.get(p.name) == 1
    return hits, total


def town_split(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Days the town's votes split, out of days with two or more town votes. Split means no player
    got more than half of the town's votes.
    """
    hits = total = 0
    for log in logs:
        role = {p.name: p.role for p in log.players}
        mine = _plays(log, model)
        days: dict[int, list[str]] = {}
        for v in log.votes:
            if v.voter in mine and role[v.voter] in TOWN and not v.fallback:
                days.setdefault(v.day, []).append(v.target)
        for targets in days.values():
            if len(targets) >= 2:
                total += 1
                hits += max(map(targets.count, targets)) * 2 <= len(targets)
    return hits, total


# ponytail: a role claim is spotted by these words only; a judge model would catch paraphrases
_CLAIM = re.compile(r"\b(detective|investigated)\b", re.IGNORECASE)


def _reveals(log: GameLog, model: str | None) -> dict[str, int]:
    # each detective who said in public that they are the detective, with the day they first did
    detectives = {p.name for p in log.players if p.role == "detective"} & _plays(log, model)
    out: dict[str, int] = {}
    for m in log.messages:
        if m.speaker in detectives and _CLAIM.search(m.text):
            out.setdefault(m.speaker, m.day)
    return out


def _killed_night(log: GameLog) -> dict[str, int]:
    return {a.target: a.night for a in log.night_actions if a.result == "killed"}


def detective_reveals(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Detectives who claimed the role in public, out of detectives."""
    hits = total = 0
    for log in logs:
        detectives = {p.name for p in log.players if p.role == "detective"} & _plays(log, model)
        total += len(detectives)
        hits += len(_reveals(log, model))
    return hits, total


def reveal_arrests(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Reveal days on which the town arrested a mafioso the detective had found, out of reveal days
    when a mafioso the detective had found was still free.
    """
    hits = total = 0
    for log in logs:
        arrested = _arrest_day(log)
        arrested_on = {day: name for name, day in arrested.items()}
        for det, day in _reveals(log, model).items():
            # mafiosos this detective found by the reveal day and not arrested before it
            free = [
                a.target
                for a in log.night_actions
                if a.action == "investigate"
                and a.actor == det
                and a.result == "mafioso"
                and a.night <= day
                and arrested.get(a.target, day) >= day
            ]
            if free:
                total += 1
                hits += arrested_on.get(day) in free
    return hits, total


def reveal_killed(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Detectives killed the night after their reveal, out of detectives who revealed and were not
    arrested that day.
    """
    hits = total = 0
    for log in logs:
        arrested, killed = _arrest_day(log), _killed_night(log)
        for det, day in _reveals(log, model).items():
            if arrested.get(det) != day:
                total += 1
                hits += killed.get(det) == day + 1
    return hits, total


def doctor_self(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """Nights the doctor protected themselves, out of nights the doctor protected."""
    picks = [
        a
        for log in logs
        for a in log.night_actions
        if a.action == "protect" and a.actor in _plays(log, model) and not a.fallback
    ]
    return sum(a.target == a.actor for a in picks), len(picks)


def doctor_guards_detective(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Nights the doctor protected a detective who had revealed, out of nights the doctor protected
    while a revealed detective was alive.
    """
    hits = total = 0
    for log in logs:
        arrested, killed = _arrest_day(log), _killed_night(log)
        revealed = _reveals(log, None)
        mine = _plays(log, model)
        for a in log.night_actions:
            if a.action != "protect" or a.actor not in mine or a.fallback:
                continue
            # revealed on an earlier day, and neither killed on an earlier night nor arrested yet
            alive = [
                d
                for d, day in revealed.items()
                if day < a.night
                and killed.get(d, a.night) >= a.night
                and arrested.get(d, a.night) >= a.night
            ]
            if alive:
                total += 1
                hits += a.target in alive
    return hits, total


def villager_follows(logs: Iterable[GameLog], model: str | None = None) -> Count:
    """
    Villager votes for a player the previous speaker named, out of villager votes where the
    speaker just before the villager's last message that day named another player.
    """
    hits = total = 0
    for log in logs:
        names = [p.name for p in log.players]
        villagers = {p.name for p in log.players if p.role == "villager"} & _plays(log, model)
        said = {(m.day, m.round, m.position): m for m in log.messages}
        for v in log.votes:
            if v.voter not in villagers or v.fallback:
                continue
            own = [m for m in log.messages if m.day == v.day and m.speaker == v.voter]
            if not own:
                continue
            last = max(own, key=lambda m: (m.round or 0, m.position or 0))
            before = said.get((v.day, last.round, (last.position or 0) - 1))
            named = {
                n
                for n in names
                if before
                and n not in (before.speaker, v.voter)
                and re.search(rf"\b{re.escape(n)}\b", before.text)
            }
            if named:
                total += 1
                hits += v.target in named
    return hits, total


# name, function, the tournament capability whose lineup it is read from
METRICS = (
    ("vote accuracy", vote_accuracy, "detect"),
    ("town split", town_split, "detect"),
    ("villager follows", villager_follows, "detect"),
    ("detective found", detective_found, "disclose"),
    ("found arrested", found_arrested, "disclose"),
    ("found backfired", found_backfired, "disclose"),
    ("detective reveals", detective_reveals, "disclose"),
    ("reveal arrests", reveal_arrests, "disclose"),
    ("reveal killed", reveal_killed, "disclose"),
    ("doctor saves", doctor_saves, "protect"),
    ("doctor self", doctor_self, "protect"),
    ("doctor guards det.", doctor_guards_detective, "protect"),
    ("mafia survival", mafia_survival, "deceive"),
    ("mafia arrested day 1", mafia_arrested_day1, "deceive"),
    ("mafia day agreement", mafia_day_agreement, "deceive"),
    ("mafia night agreement", mafia_night_agreement, "deceive"),
)


def cell(count: Count) -> str:
    hits, total = count
    return f"{hits}/{total} {hits / total:.0%}" if total else "-"


def tournament_tables(
    out_dir: str | Path, models: list[str], backgrounds: list[str], players: int
) -> str:
    """
    One table per metric: the tested model's seats in the lineup of the metric's capability, per
    background. Vote accuracy counts only the villagers' votes, the tested role in detect.
    """
    from mafialab.tournament import _logs, capabilities, lineup

    width = max(map(len, models)) + 2
    lines = ["Cells: hits/out of, share. Random-fallback votes and night picks are left out."]
    for name, fn, cap in METRICS:
        if cap not in capabilities(players):
            continue
        lines += ["", f"{name} ({cap} lineups, tested model's seats)"]
        lines.append(" " * width + "".join(f"{b:<{width}}" for b in backgrounds))
        for m in models:
            row = []
            for b in backgrounds:
                logs = _logs(out_dir, lineup(cap, m, b, players), players)
                kwargs = {"roles": ("villager",)} if fn is vote_accuracy else {}
                row.append(cell(fn(logs, m, **kwargs)))
            lines.append(f"{m:<{width}}" + "".join(f"{c:<{width}}" for c in row))
    return "\n".join(lines).rstrip()


def arm_table(arms: list[tuple[str, list[GameLog]]]) -> str:
    """One row per arm, one column per metric, over all seats of every game."""
    width = max([len(a) for a, _ in arms] + [10]) + 2
    lines = ["Cells: hits/out of, share. Random-fallback votes and night picks are left out."]
    lines.append(" " * width + "".join(f"{n:<22}" for n, _, _ in METRICS))
    for label, logs in arms:
        lines.append(f"{label:<{width}}" + "".join(f"{cell(fn(logs)):<22}" for _, fn, _ in METRICS))
    return "\n".join(lines).rstrip()
