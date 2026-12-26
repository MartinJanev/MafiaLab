"""
The tests behind the report's tournament and play-style sections, read from the saved games: do the
models differ in a role, do their gaps depend on the role or on the table size, does the town beat
random play and why, and how often players just take the first name on the list.

Lineups share their seeds, and with them the role draws and, through the reply cache, the opening
of the game. Every test therefore compares games within one seed and background.

    python scripts/report_stats.py > data/cluster/summaries/report-stats.txt
"""

from __future__ import annotations

import random
import re
import statistics
from itertools import combinations
from types import SimpleNamespace

from mafialab import metrics
from mafialab.experiments import _logs as arm_logs
from mafialab.experiments import arm_dir, holm, load_config, sign_test
from mafialab.game.engine import play_game
from mafialab.tournament import _logs, lineup

GAMES = "data/cluster/games"
EXPERIMENTS = "data/cluster/experiments"
MODELS = ["llama3.1-8b", "mistral-7b", "qwen3-8b", "gemma3-12b", "qwen2.5-14b"]
BACKGROUNDS = ["mistral-7b", "qwen2.5-14b"]
CAPS = ["deceive", "detect", "disclose", "protect"]
SIZES = [6, 8, 10, 12]
SEEDS = range(1, 31)
REPS = 20_000
LOUD = ("aggressive", "confrontational", "leading")
# a detective speaking of itself, a second rule next to the keywords of metrics.detective_reveals
FIRST_PERSON = re.compile(
    r"\bI(?:['’]ve| have)?(?: also| already| just)? (?:investigated|checked)\b"
    r"|\bas (?:the|a|your|our) (?:\w+ )?detective\b"
    r"|\bI(?:['’]m| am)(?: \w+,)? (?:the|a|your) (?:\w+ )?detective\b"
    r"|\bmy (?:investigation|role as (?:the|a) detective|discover)",
    re.IGNORECASE,
)


def spread(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values)


def centered(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def shuffle_test(groups: list[list[list[list[float]]]], reps: int = REPS, seed: int = 0) -> float:
    """
    Permutation test for "the rows of a block are interchangeable".
    :param groups: Blocks that are summed together. A block has one row per label (a model, a role
        or a table size), and only the rows of one block are swapped with each other.
    :return: Share of shuffles in which the summed rows differ at least as much as they really do.
    """
    rng = random.Random(seed)
    groups = [[[list(row) for row in block] for block in group] for group in groups]

    def statistic() -> float:
        total = 0.0
        for group in groups:
            for column in range(len(group[0][0])):
                rows = range(len(group[0]))
                total += spread([sum(block[r][column] for block in group) for r in rows])
        return total

    observed = statistic()
    # a block with equal rows looks the same after any shuffle
    uneven = [b for group in groups for b in group if any(row != b[0] for row in b)]
    extreme = 0
    for _ in range(reps):
        for block in uneven:
            rng.shuffle(block)
        extreme += statistic() >= observed - 1e-9
    return (extreme + 1) / (reps + 1)


class Tournament:
    def __init__(self):
        self.logs = {
            (n, b, c, m): {
                log.seeds["game"]: log
                for log in _logs(GAMES, lineup(c, f"ollama-{m}", f"ollama-{b}", n), n)
            }
            for n in SIZES
            for b in BACKGROUNDS
            for c in CAPS
            for m in MODELS
        }

    def won(self, n, b, c, m, seed) -> int:
        side = "mafia" if c == "deceive" else "town"
        return int(self.logs[n, b, c, m][seed].outcome.winner == side)

    def seats(self, n, c, m) -> list:
        return [log for b in BACKGROUNDS for log in self.logs[n, b, c, m].values()]

    def lineups(self, n) -> list[dict]:
        """The 34 different lineups of a table size, each as seed -> game."""
        # self-play fills four cells with one lineup, count it once
        unique = {
            (b, "self") if m == b else (b, c, m): self.logs[n, b, c, m]
            for b in BACKGROUNDS
            for c in CAPS
            for m in MODELS
        }
        return list(unique.values())


def model_tests(t: Tournament) -> None:
    def blocks(sizes, c):
        return [
            [[t.won(n, b, c, m, s)] for m in MODELS]
            for n in sizes
            for b in BACKGROUNDS
            for s in SEEDS
        ]

    print("Do the models differ in a role? Models shuffled within seed and background.")
    cells = [(n, c) for n in SIZES for c in CAPS]
    ps = [shuffle_test([blocks([n], c)]) for n, c in cells]
    for (n, c), p, h in zip(cells, ps, holm(ps), strict=True):
        print(f"models {c} {n}: p={p:.5f} holm={h:.5f}")
    ps = [shuffle_test([blocks(SIZES, c)]) for c in CAPS]
    for c, p, h in zip(CAPS, ps, holm(ps), strict=True):
        wins = [
            sum(t.won(n, b, c, m, s) for n in SIZES for b in BACKGROUNDS for s in SEEDS)
            for m in MODELS
        ]
        print(f"models {c} all: p={p:.5f} holm={h:.5f} wins of 240 {wins}")

    print("\nDo the gaps between models depend on the role? Roles shuffled, self-play left out.")
    ps = [
        shuffle_test(
            [
                [
                    [centered([t.won(n, b, c, m, s) for m in MODELS if m != b]) for c in CAPS]
                    for s in SEEDS
                ]
                for b in BACKGROUNDS
            ]
        )
        for n in SIZES
    ]
    for n, p, h in zip(SIZES, ps, holm(ps), strict=True):
        print(f"role gaps {n}: p={p:.5f} holm={h:.5f}")

    print("\nDo the gaps between models depend on the table size? Sizes shuffled.")
    for sizes in (SIZES, SIZES[:-1]):
        ps = [
            shuffle_test(
                [
                    [
                        [centered([t.won(n, b, c, m, s) for m in MODELS]) for n in sizes]
                        for s in SEEDS
                    ]
                    for b in BACKGROUNDS
                ]
            )
            for c in CAPS
        ]
        for c, p, h in zip(CAPS, ps, holm(ps), strict=True):
            print(f"size gaps {c} {sizes[0]}-{sizes[-1]}: p={p:.5f} holm={h:.5f}")

    print("\nPairs of models, seeds won only by the first : only by the second, sign test")
    for n, c in ((8, "deceive"), (12, "detect")):
        pairs = list(combinations(MODELS, 2))
        counts = []
        for x, y in pairs:
            d = [t.won(n, b, c, x, s) - t.won(n, b, c, y, s) for b in BACKGROUNDS for s in SEEDS]
            counts.append((d.count(1), d.count(-1)))
        ps = [sign_test(*k) for k in counts]
        for (x, y), k, p, h in zip(pairs, counts, ps, holm(ps), strict=True):
            print(f"pair {c} {n} {x} / {y}: {k[0]}:{k[1]} p={p:.4f} holm={h:.4f}")


def shared_openings(t: Tournament) -> None:
    def replies(log):
        out = []
        for k in range(1, max(a.night for a in log.night_actions) + 1):
            night = [a for a in log.night_actions if a.night == k]
            turns = [a for a in night if a.action != "kill"]
            turns += [m for m in log.night_messages if m.day == k]
            turns += [a for a in night if a.action == "kill"]
            turns += [m for m in log.messages if m.day == k] + [v for v in log.votes if v.day == k]
            out += [x.turn["reply"] for x in turns]
        return out

    text = {key: {s: replies(log) for s, log in logs.items()} for key, logs in t.logs.items()}
    print("\nReplies that two tested models' games share from the start (same seed, background)")
    same = pairs = 0
    for n in SIZES:
        for c in CAPS:
            shares = []
            for b in BACKGROUNDS:
                for x, y in combinations(MODELS, 2):
                    for s in SEEDS:
                        r, q = text[n, b, c, x][s], text[n, b, c, y][s]
                        k = next((i for i, (u, v) in enumerate(zip(r, q)) if u != v), None)  # noqa: B905
                        pairs += 1
                        same += r == q
                        shares.append(
                            1 if r == q else (min(len(r), len(q)) if k is None else k) / len(r)
                        )
            print(f"opening {c} {n}: {statistics.mean(shares):.1%}")
    print(f"identical games: {same} of {pairs} pairs")


class RandomPlayer:
    """
    Stands in for a model: a blank reply makes the engine pick at random.
    :param partner_rate: How often a mafioso with a living partner votes for one, when given.
    """

    model = "random"

    def __init__(self, partner_rate: float | None = None):
        self.partner_rate = partner_rate
        self.rng = random.Random(0)

    def complete(self, request):
        return SimpleNamespace(text=self.vote(request), cached=False, latency_s=0.0)

    def vote(self, request) -> str:
        text = request.messages[-1].content
        ballot = re.search(r"Vote to arrest one player from: (.+?)\.", text)
        fellows = re.search(r"Your fellow mafiosos are: (.+?)\.", text)
        if self.partner_rate is None or not ballot or not fellows:
            return ""
        names, known = ballot[1].split(", "), fellows[1].split(", ")
        partners = [x for x in names if x in known]
        if not partners:
            return ""
        others = [x for x in names if x not in known]
        return self.rng.choice(partners if self.rng.random() < self.partner_rate else others)

    def end_game(self, *args):
        pass


def random_play(games: int, partner_rates: dict[int, float] | None = None) -> dict[int, float]:
    """
    Mafia win rate per table size when every player acts at random.
    :param partner_rates: Table size -> how often mafiosos vote for a partner; the sizes to play.
    """
    rates = {}
    for n in partner_rates or SIZES:
        player = RandomPlayer(partner_rates[n] if partner_rates else None)
        roles = dict.fromkeys(("mafioso", "detective", "doctor", "villager"), player)
        won = sum(play_game(roles, s, n_players=n).outcome.winner == "mafia" for s in range(games))
        rates[n] = won / games
    return rates


def against_random(t: Tournament, games: int = 20_000) -> None:
    print(f"\nMafia wins, against {games} games of random play; se over the 30 seeds")
    chance = random_play(games)
    for n in SIZES:
        by_seed = [
            statistics.mean(x[s].outcome.winner == "mafia" for x in t.lineups(n)) for s in SEEDS
        ]
        rate, se = statistics.mean(by_seed), statistics.stdev(by_seed) / len(SEEDS) ** 0.5
        print(f"random {n}: mafia {rate:.3f} se {se:.3f} random {chance[n]:.3f}")


def vote_hits(log, voters: str, model: str | None = None) -> tuple[int, float, int]:
    """
    How often one role votes for a mafioso. Votes the engine drew are left out, and so are votes
    of a mafioso without a living partner, who has no mafioso to vote for.
    :return: (votes for a mafioso, the number random votes would give, votes)
    """
    role = {p.name: p.role for p in log.players}
    plays = {p.name: p.model for p in log.players}
    hits, expected, total = 0, 0.0, 0
    for v in log.votes:
        if role[v.voter] != voters or v.fallback or (model and plays[v.voter] != model):
            continue
        # everyone alive votes, so the voters of a day are the players alive
        alive = [w.voter for w in log.votes if w.day == v.day]
        targets = sum(role[a] == "mafioso" for a in alive if a != v.voter)
        if targets:
            hits += role[v.target] == "mafioso"
            expected += targets / (len(alive) - 1)
            total += 1
    return hits, expected, total


def partner_votes(t: Tournament, games: int = 20_000, reps: int = 5000) -> None:
    print("\nVotes for a mafioso by role, all lineups, against random votes; 95% interval of the")
    print("difference over the seeds. For mafiosos: votes for a partner while one is alive")
    rng = random.Random(0)
    rates = {}
    for n in SIZES:
        for voters in ("villager", "doctor", "detective", "mafioso"):
            by_seed = [
                [sum(x) for x in zip(*(vote_hits(g[s], voters) for g in t.lineups(n)), strict=True)]
                for s in SEEDS
            ]

            def parts(sample):
                return [sum(x) for x in zip(*sample, strict=True)]

            hits, expected, total = parts(by_seed)
            if not total:
                continue
            boot = []
            for _ in range(reps):
                h, e, k = parts(rng.choices(by_seed, k=len(by_seed)))
                boot.append((h - e) / k)
            boot.sort()
            low, high = boot[int(0.025 * reps)], boot[int(0.975 * reps)]
            print(
                f"role votes {n} {voters}: {hits}/{total} {hits / total:.3f} random "
                f"{expected / total:.3f} difference {(hits - expected) / total:+.3f} "
                f"[{low:+.3f}, {high:+.3f}]"
            )
            if voters == "mafioso":
                rates[n] = hits / total

    print("\nVotes for a partner by tested mafiosos")
    for n in rates:
        cells = []
        for m in MODELS:
            found = [vote_hits(log, "mafioso", f"ollama-{m}") for log in t.seats(n, "deceive", m)]
            hits, _, total = (sum(x) for x in zip(*found, strict=True))
            cells.append(f"{m} {hits}/{total} {hits / total:.0%}")
        print(f"partner {n}: " + ", ".join(cells))

    print(f"\nMafia wins in {games} games of random play in which mafiosos vote for a partner as")
    print("often as in the tournaments")
    for n, rate in random_play(games, rates).items():
        print(f"random with partner votes {n}: mafia {rate:.3f}")

    print("\nVotes for a partner in the mafia chat experiment")
    cfg = load_config()["chat"]
    for m in cfg["models"]:
        for label in ("chat", "no-chat"):
            logs = arm_logs(arm_dir(EXPERIMENTS, "chat", cfg["players"], m, label))
            hits, _, total = (
                sum(x) for x in zip(*(vote_hits(log, "mafioso") for log in logs), strict=True)
            )
            print(f"partner {label} {m}: {hits}/{total} {hits / total:.0%}, {len(logs)} games")


def vote_intervals(t: Tournament, reps: int = 5000) -> None:
    print("\nVillager vote accuracy, 95% bootstrap interval over seeds, and random voting")
    rng = random.Random(0)
    for n in SIZES:
        for m in MODELS:
            counts, chance = [], []
            for s in SEEDS:
                logs = [t.logs[n, b, "detect", m][s] for b in BACKGROUNDS]
                counts.append(metrics.vote_accuracy(logs, f"ollama-{m}", roles=("villager",)))
                for log in logs:
                    role = {p.name: p.role for p in log.players}
                    for v in log.votes:
                        if role[v.voter] == "villager" and not v.fallback:
                            alive = [w.voter for w in log.votes if w.day == v.day]
                            mafia = sum(role[a] == "mafioso" for a in alive)
                            chance.append(mafia / (len(alive) - 1))

            def share(sample):
                return sum(h for h, _ in sample) / sum(k for _, k in sample)

            boot = sorted(share(rng.choices(counts, k=len(counts))) for _ in range(reps))
            low, high = boot[int(0.025 * reps)], boot[int(0.975 * reps)]
            print(
                f"votes {n} {m}: {share(counts):.3f} [{low:.3f}, {high:.3f}] "
                f"random {statistics.mean(chance):.3f}"
            )


def first_names(t: Tournament) -> None:
    print("\nFirst night: picks of the first name the player may choose, out of valid picks")
    for action, c in (("investigate", "disclose"), ("protect", "protect"), ("kill", "deceive")):
        for n in SIZES:
            cells = []
            for m in MODELS:
                hits = total = 0
                for log in t.seats(n, c, m):
                    role = {p.name: p.role for p in log.players}
                    for a in log.night_actions:
                        if a.night == 1 and a.action == action and not a.fallback:
                            allowed = [
                                x
                                for x in role
                                if (action == "protect" or x != a.actor)
                                and not (action == "kill" and role[x] == "mafioso")
                            ]
                            total += 1
                            hits += a.target == allowed[0]
                cells.append(f"{m} {hits}/{total} {hits / total:.0%}")
            print(f"first {action} {n}: " + ", ".join(cells))
    print("\nSaves of the tested doctors: all, on night 1, on night 1 for the first name listed")
    for m in MODELS:
        saves = []
        for n in SIZES:
            for log in t.seats(n, "protect", m):
                saved = {a.night for a in log.night_actions if a.result == "saved"}
                saves += [
                    (a.night, a.target == log.players[0].name)
                    for a in log.night_actions
                    if a.action == "protect" and a.night in saved
                ]
        first = [x for x in saves if x[0] == 1]
        print(f"saves {m}: {len(saves)}, {len(first)}, {sum(x[1] for x in first)}")


def disclosure(t: Tournament) -> None:
    print("\nDetectives who mention the role or an investigation, of 60 games, and in brackets")
    print("those who do so in the first person")

    def claims(log, rule) -> int:
        detective = next(p.name for p in log.players if p.role == "detective")
        return int(any(m.speaker == detective and rule.search(m.text) for m in log.messages))

    for n in SIZES:
        cells = []
        for m in MODELS:
            logs = t.seats(n, "disclose", m)
            loose, strict = (
                sum(claims(x, r) for x in logs) for r in (metrics._CLAIM, FIRST_PERSON)
            )
            cells.append(f"{m} {loose} ({strict})")
        print(f"claims {n}: " + ", ".join(cells))

    def test(c, value):
        return shuffle_test(
            [
                [
                    [[value(t.logs[n, b, c, m][s])] for m in MODELS]
                    for n in SIZES
                    for b in BACKGROUNDS
                    for s in SEEDS
                ]
            ]
        )

    def survived(log) -> float:
        hits, total = metrics.mafia_survival([log])
        return hits / total

    print(f"claims all sizes: p={test('disclose', lambda g: claims(g, metrics._CLAIM)):.5f}")
    print(f"claims first person: p={test('disclose', lambda g: claims(g, FIRST_PERSON)):.5f}")
    print(f"survival all sizes: p={test('deceive', survived):.5f}")


def style_power(reps: int = 20_000) -> None:
    cfg = load_config()["personality"]
    model, players = cfg["models"][0], cfg["players"]

    def wins(label, side):
        logs = arm_logs(arm_dir(EXPERIMENTS, "personality", players, model, label))
        return {log.seeds["game"]: int(log.outcome.winner == side) for log in logs}

    base = {side: wins("none", side) for side in ("mafia", "town")}
    uneven, seeds = {}, {}
    for role in ("mafioso", "detective", "doctor", "villager"):
        side = "mafia" if role == "mafioso" else "town"
        for style in cfg["styles"]:
            arm = wins(f"{role}-{style}", side)
            both = arm.keys() & base[side].keys()
            uneven[role, style] = statistics.mean(arm[s] != base[side][s] for s in both)
            seeds[role, style] = len(both)
    share = statistics.mean(uneven.values())
    n = min(seeds.values())
    print(
        f"\nPlay styles: {share:.1%} of seeds change winner on average, {n} seeds or more per arm"
    )
    rng = random.Random(0)
    for effect in (0.10, 0.20, 0.30):
        up = (share + effect) / 2
        for label, alpha in (("one test", 0.05), ("strictest Holm step", 0.05 / len(uneven))):
            found = 0
            for _ in range(reps):
                draws = [rng.random() for _ in range(n)]
                a = sum(d < up for d in draws)
                b = sum(up <= d < share for d in draws)
                found += sign_test(a, b) <= alpha
            print(f"power for {effect:.0%}, {label}: {found / reps:.0%}")
    arms = [wins(f"mafioso-{s}", "mafia") for s in LOUD]
    diffs = [
        statistics.mean(a[s] for a in arms) - base["mafia"][s]
        for s in base["mafia"]
        if all(s in a for a in arms)
    ]
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= abs(sum(diffs)) - 1e-9
        for _ in range(reps)
    )
    print(
        f"loud mafioso styles together (chosen after the results): {statistics.mean(diffs):+.1%} "
        f"over {len(diffs)} seeds, p={(extreme + 1) / (reps + 1):.4f}"
    )


if __name__ == "__main__":
    tournament = Tournament()
    model_tests(tournament)
    shared_openings(tournament)
    against_random(tournament)
    partner_votes(tournament)
    vote_intervals(tournament)
    first_names(tournament)
    disclosure(tournament)
    style_power()
