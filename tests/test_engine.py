from __future__ import annotations

import hashlib
import itertools
import json
import random
import re

import pytest

from mafialab.game.engine import play_game
from mafialab.game.log import load_game, save_game
from mafialab.game.prompts import STYLES, personality
from mafialab.llm import DiskCache, FakeLLM, LLMError, ManagedClient

ROLES = ("mafioso", "detective", "villager")


def scripted(vote_for, night=lambda name, c: c[0]):
    # vote_for and night: (name, candidates) -> the name to vote for or act on at night
    def respond(request):
        prompt = request.prompt_text()
        name = re.search(r"You're (\w+) and the other players", prompt)[1]
        if "#VOTING TIME:" in prompt or "#NIGHT" in prompt:
            candidates = re.search(r"from: (.*)\.\n", prompt)[1].split(", ")
            pick = vote_for if "#VOTING TIME:" in prompt else night
            return f"{pick(name, candidates)}\nBecause."
        return f'"I am {name}." \n Reasoning.'

    llm = FakeLLM(respond)
    return llm, dict.fromkeys(ROLES, llm)


def classic(seed):
    # roles are dealt before any model call, so they depend on the seed only; with this night
    # the detective investigates the mafioso and the mafioso kills a villager
    roles = {p.name: p.role for p in play_game(scripted(lambda name, c: c[0])[1], seed).players}

    def night(name, candidates):
        mafia = [n for n in candidates if roles[n] == "mafioso"]
        return mafia[0] if mafia else next(n for n in candidates if roles[n] == "villager")

    return night


def roles_for(seed):
    log = play_game(scripted(lambda name, c: c[0], classic(seed))[1], seed)
    kill = next(a for a in log.night_actions if a.action == "kill")
    return {p.role: p.name for p in log.players if p.alive_at_start_of_day} | {
        "victim": kill.target
    }


def test_progress_reports_every_request():
    lines = []
    play_game(scripted(lambda name, c: c[0], classic(1))[1], seed=1, progress=lines.append)
    replies = [line for line in lines if not line.startswith(("Day", "Night"))]
    assert len(replies) == 11
    kinds = r"\) (investigate|kill|discussion|vote) \(\d+\.\d+s\): \S"
    assert all(re.search(kinds, line) for line in replies)
    assert any(re.match(r"Day 1: \w+ \(\w+\) arrested", line) for line in lines)
    assert any(re.match(r"Night 1: \w+ \(villager\) killed", line) for line in lines)


def test_same_seed_same_log():
    first = play_game(scripted(lambda name, c: c[0])[1], seed=7)
    again = play_game(scripted(lambda name, c: c[0])[1], seed=7)
    other = play_game(scripted(lambda name, c: c[0])[1], seed=8)
    assert first.model_dump() == again.model_dump()
    assert first.model_dump() != other.model_dump()


def test_town_wins_when_the_mafioso_is_voted_out():
    roles = roles_for(3)
    llm, clients = scripted(
        lambda name, c: roles["mafioso"] if roles["mafioso"] in c else c[0], classic(3)
    )
    log = play_game(clients, seed=3)
    assert log.outcome.winner == "town"
    assert log.outcome.arrested == roles["mafioso"]
    assert log.day_results[0].tally[roles["mafioso"]] == 2
    assert not log.day_results[0].tie_break
    # two night actions, two rounds of three speakers, then three votes
    assert len(llm.calls) == 2 + 2 * 3 + 3
    assert all(m.parse_ok and m.text.startswith("I am") for m in log.messages)
    assert [m.round for m in log.messages] == [1, 1, 1, 2, 2, 2]
    # the last vote prompt has the whole discussion, with the voter's own lines as "You: ..."
    last = llm.calls[-1].prompt_text()
    voter = log.votes[-1].voter
    assert f'You: "I am {voter}."' in last
    assert last.count('"I am ') == 6
    assert roles["victim"] not in re.search(r"from: (.*)\.", last)[1]


def test_mafia_wins_when_the_detective_is_voted_out():
    roles = roles_for(5)
    det, maf = roles["detective"], roles["mafioso"]
    log = play_game(scripted(lambda name, c: maf if name == det else det, classic(5))[1], seed=5)
    assert log.outcome == log.outcome.model_validate(
        {"winner": "mafia", "arrested": det, "reason": f"{det} arrested on day 1"}
    )
    assert log.day_results[0].arrested_role == "detective"


def test_three_way_tie_is_broken_at_random():
    def next_in_circle(name, candidates):
        alive = sorted([*candidates, name])
        return alive[(alive.index(name) + 1) % 3]

    arrested = set()
    for seed in range(20):
        result = play_game(scripted(next_in_circle, classic(seed))[1], seed).day_results[0]
        assert result.tie_break
        assert sorted(result.tied_candidates) == sorted(result.tally)
        assert set(result.tally.values()) == {1}
        arrested.add(result.arrested_role)
    assert arrested == {"mafioso", "detective", "villager"}


def test_unparseable_replies_mean_silence_and_random_votes():
    llm = FakeLLM(lambda request: "Hmm, let me think.")
    log = play_game(dict.fromkeys(ROLES, llm), seed=1)
    assert all(m.silent and not m.parse_ok and m.text == "" for m in log.messages)
    assert all(v.fallback and v.target != v.voter for v in log.votes)
    assert "remained silent." in llm.calls[-1].prompt_text()
    assert log.messages[0].turn == {"reply": "Hmm, let me think."}
    assert log.votes[0].turn == {
        "reply": "Hmm, let me think.",
        "retry": {"reply": "Hmm, let me think."},
    }


def test_a_vote_that_is_not_a_name_is_asked_once_more():
    # the first vote reply is more discussion, the retry gives the name
    def respond(request):
        prompt = request.prompt_text()
        if "#VOTING TIME:" not in prompt and "#NIGHT" not in prompt:
            return '"Hello."'
        if "did not start with a name" not in prompt:
            return '"We need to look at who is pushing a narrative."'
        return re.search(r"from: (\w+)", prompt)[1]

    log = play_game(dict.fromkeys(ROLES, FakeLLM(respond)), seed=1)
    assert log.votes and not any(v.fallback for v in log.votes)
    assert not any(a.fallback for a in log.night_actions if a.turn)
    assert all(v.turn["retry"]["reply"] == v.target for v in log.votes)


def test_engine_log_round_trips(tmp_path):
    log = play_game(scripted(lambda name, c: c[0])[1], seed=2, aliases=dict.fromkeys(ROLES, "x"))
    assert load_game(save_game(log, tmp_path / "game.json")) == log
    assert {p.model for p in log.players} == {"x"}


def test_cached_seed_replays_a_nondeterministic_model(tmp_path):
    def game(llm):
        client = ManagedClient(llm, cache=DiskCache(tmp_path / "cache.sqlite"))
        return play_game(dict.fromkeys(ROLES, client), seed=4)

    noisy = FakeLLM(lambda request: random.choice(['"Alice!"', '"Bob!"', "Charlie", "Diana"]))
    first = game(noisy)
    replay = game(FakeLLM(fail_times=99))  # any uncached request would raise
    assert replay == first


def test_a_halted_game_leaves_nothing_in_the_cache(tmp_path):
    cache = DiskCache(tmp_path / "cache.sqlite")
    halting = ManagedClient(FakeLLM(['"Hi."'] * 3, model="m"), cache=cache)
    with pytest.raises(LLMError):
        play_game(dict.fromkeys(ROLES, halting), seed=4)
    assert cache._conn.execute("SELECT COUNT(*) FROM responses").fetchone() == (0,)
    finishing = ManagedClient(FakeLLM(default='"Hi."', model="m"), cache=cache)
    play_game(dict.fromkeys(ROLES, finishing), seed=4)
    # 11 turns, and the 5 picks are asked twice since "Hi." is not a name
    assert cache._conn.execute("SELECT COUNT(*) FROM responses").fetchone() == (16,)


def test_four_player_first_night_is_played_by_the_models():
    llm, clients = scripted(lambda name, c: c[0], classic(2))
    log = play_game(clients, seed=2)
    roles = {p.name: p.role for p in log.players}
    investigate, kill = log.night_actions
    assert roles[investigate.target] == "mafioso" and investigate.result == "mafioso"
    assert roles[kill.target] == "villager" and kill.result == "killed"
    assert investigate.turn and kill.turn and not investigate.fallback and not kill.fallback
    assert [r.tags["action"] for r in llm.calls[:2]] == ["investigate", "kill"]
    detective = next(n for n, r in roles.items() if r == "detective")
    seen = [r.prompt_text() for r in llm.calls if r.tags["player"] == detective][-1]
    assert (
        f"You investigated {investigate.target} and discovered that they are the mafioso." in seen
    )


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _four_player_games():
    games = []
    for seed in range(1, 6):
        llm, clients = scripted(lambda name, c: c[-1])
        log = play_game(clients, seed=seed)
        games.append(
            {
                "prompts": [r.prompt_text() for r in llm.calls],
                "log": log.model_dump(
                    mode="json", exclude={"schema_version", "metadata"}, exclude_none=True
                ),
            }
        )
    return games


SAVED_SEED = 1  # the doctor guards the first kill target
FOUR_GOLDEN = "ccec84a2b73ac3e7de7109fcc420cdfbbe1468dd50e0a86490745fa0a1bd9f02"


def test_four_player_games_are_unchanged():
    assert _digest(_four_player_games()) == FOUR_GOLDEN


def chooser(pick):
    # pick(name, kind, candidates) -> name; kind is "vote" or the night action
    def respond(request):
        prompt = request.prompt_text()
        name = re.search(r"You're (\w+) and the other players", prompt)[1]
        night = re.search(r"Choose a player to (\w+) from: (.*)\.\n", prompt)
        if night:
            return pick(name, night[1], night[2].split(", "))
        if "#VOTING TIME:" in prompt:
            return pick(name, "vote", re.search(r"from: (.*)\.\n", prompt)[1].split(", "))
        return f'"I am {name}."'

    llm = FakeLLM(respond)
    return llm, dict.fromkeys(("mafioso", "doctor", "detective", "villager"), llm)


@pytest.mark.parametrize("n", [5, 9, 12])
def test_larger_games_end_and_never_prompt_the_dead(n):
    for seed in range(1, 8):
        pick = random.Random(seed).choice
        llm, clients = chooser(lambda name, kind, c, pick=pick: pick(c))
        log = play_game(clients, seed=seed, n_players=n)
        roles = {p.name: p.role for p in log.players}
        assert log.config.preset == "mafia" and len(log.players) == n
        # when each dead player left the game, as (day, phase) with phase 0 = night, 1 = day
        out = {a.target: (a.night, 0) for a in log.night_actions if a.result == "killed"}
        out |= {d.arrested: (d.day, 1) for d in log.day_results}
        for request in llm.calls:
            tags = request.tags
            phase = 0 if tags["action"] in ("investigate", "protect", "kill") else 1
            assert (int(tags["day"]), phase) <= out.get(tags["player"], (n, 1))
        mafia_left = [p for p in roles if roles[p] == "mafioso" and p not in out]
        assert log.outcome.winner == ("mafia" if mafia_left else "town")


def test_protected_target_survives():
    # the killer and the doctor both pick the first candidate
    llm, clients = chooser(lambda name, kind, c: c[0])
    log = play_game(clients, seed=SAVED_SEED, n_players=5)
    kill = next(a for a in log.night_actions if a.action == "kill")
    protect = next(a for a in log.night_actions if a.action == "protect")
    assert kill.target == protect.target and kill.result == "saved"
    assert any("Nobody was found dead." in r.prompt_text() for r in llm.calls)


def test_day_two_remembers_day_one_votes():
    llm, clients = chooser(lambda name, kind, c: c[0])
    log = play_game(clients, seed=2, n_players=9)
    assert len(log.day_results) >= 2
    first = log.day_results[0]
    later = [r.prompt_text() for r in llm.calls if "Day 2 begins." in r.prompt_text()]
    assert later and all(f"{first.arrested} was arrested." in p for p in later)
    assert all("voted for" in p for p in later)


def _out(log):
    out = {a.target for a in log.night_actions if a.result == "killed"}
    return out | {d.arrested for d in log.day_results}


def test_mafia_wins_at_parity():
    for seed in range(1, 12):
        pick = random.Random(seed).choice
        _, clients = chooser(lambda name, kind, c, pick=pick: pick(c))
        log = play_game(clients, seed=seed, n_players=8)
        alive = [p.role for p in log.players if p.name not in _out(log)]
        mafia = alive.count("mafioso")
        if log.outcome.winner == "mafia":
            assert mafia == len(alive) - mafia >= 1
        else:
            assert mafia == 0


def test_doctor_never_protects_the_same_player_twice_in_a_row():
    # a doctor who always protects themself would repeat every night without the rule
    _, clients = chooser(lambda name, kind, c: name if kind == "protect" and name in c else c[0])
    nights = 0
    for seed in range(1, 6):
        log = play_game(clients, seed=seed, n_players=9)
        protects = [a.target for a in log.night_actions if a.action == "protect"]
        assert all(a != b for a, b in itertools.pairwise(protects))
        nights = max(nights, len(protects))
    assert nights >= 2


def test_every_mafioso_picks_and_sees_the_others_pick():
    first = play_game(chooser(lambda name, kind, c: c[0])[1], seed=1, n_players=8)
    mafia = sorted(p.name for p in first.players if p.role == "mafioso")
    llm, clients = chooser(
        lambda name, kind, c: c[-1] if kind == "kill" and name == mafia[1] else c[0]
    )
    log = play_game(clients, seed=1, n_players=8)
    night1 = [a for a in log.night_actions if a.night == 1 and a.action == "kill"]
    picks = {a.actor: a.target for a in night1}
    assert sorted(picks) == mafia and picks[mafia[0]] != picks[mafia[1]]
    assert [a.result for a in night1].count("outvoted") == 1
    seen = [
        r.prompt_text()
        for r in llm.calls
        if r.tags["player"] == mafia[0] and r.tags["action"] == "discussion"
    ]
    assert seen and f"{mafia[1]} chose to kill {picks[mafia[1]]}." in seen[0]


def _larger_games():
    games = []
    for n in (5, 8, 12):
        for seed in range(1, 4):
            pick = random.Random(seed).choice
            llm, clients = chooser(lambda name, kind, c, pick=pick: pick(c))
            log = play_game(clients, seed=seed, n_players=n)
            games.append(
                {
                    "prompts": [r.prompt_text() for r in llm.calls],
                    "log": log.model_dump(
                        mode="json", exclude={"schema_version", "metadata"}, exclude_none=True
                    ),
                }
            )
    return games


LARGER_GOLDEN = "3a248baa18036f32f82bf5e6d16de600c889ee70ba30a132e80b38bc971c5d4c"


def test_larger_games_are_unchanged():
    assert _digest(_larger_games()) == LARGER_GOLDEN


def test_mafiosos_talk_in_private_before_the_kill():
    base = chooser(lambda name, kind, c: c[0])[0]

    def respond(request):
        if "MAFIA CHAT:" in request.prompt_text():
            return f'"secret from {request.tags["player"]}" \n reasoning'
        return base.complete(request).text

    mafia_llm, town_llm = FakeLLM(respond), FakeLLM(respond)
    clients = dict.fromkeys(("doctor", "detective", "villager"), town_llm)
    log = play_game(clients | {"mafioso": mafia_llm}, seed=1, n_players=8)
    mafia = [p.name for p in log.players if p.role == "mafioso"]
    chat = [(m.day, m.speaker, m.text) for m in log.night_messages if m.day == 1]
    assert chat == [(1, m, f"secret from {m}") for m in mafia]
    assert not any("secret from" in r.prompt_text() for r in town_llm.calls)
    first = {"action": "kill", "day": "1", "player": mafia[0]}
    kill = next(r.prompt_text() for r in mafia_llm.calls if r.tags == r.tags | first)
    assert (
        f'You: "secret from {mafia[0]}"' in kill and f'{mafia[1]}: "secret from {mafia[1]}"' in kill
    )
    # one mafioso has nobody to talk to
    assert (
        play_game(chooser(lambda name, kind, c: c[0])[1], seed=1, n_players=7).night_messages == []
    )


def test_a_role_can_be_shared_by_several_models():
    a, b, other = (FakeLLM(default='"Hi."', model=m) for m in ("a", "b", "other"))
    clients = dict.fromkeys(("mafioso", "doctor", "detective"), other) | {"villager": [a, b]}
    log = play_game(clients, seed=1, n_players=8)
    villagers = [p for p in log.players if p.role == "villager"]
    assert [p.model for p in villagers] == ["a", "b", "a", "b"]
    assert {r.tags["player"] for r in a.calls} <= {p.name for p in villagers[::2]}
    assert {r.tags["player"] for r in b.calls} <= {p.name for p in villagers[1::2]}


def test_only_the_tested_role_gets_the_style():
    llm, clients = chooser(lambda name, kind, c: c[0])
    log = play_game(clients, seed=1, n_players=6, personalities={"doctor": "cautious"})
    roles = {p.name: p.role for p in log.players}
    sentence = personality("cautious")
    for r in llm.calls:
        assert (sentence in r.prompt_text()) == (roles[r.tags["player"]] == "doctor")
    assert log.config.personalities == {"doctor": "cautious"}


def test_unknown_style_or_role_is_rejected():
    _, clients = chooser(lambda name, kind, c: c[0])
    with pytest.raises(ValueError, match="aggressive"):
        play_game(clients, seed=1, n_players=6, personalities={"doctor": "sneaky"})
    with pytest.raises(ValueError, match="doctor"):
        play_game(clients, seed=1, n_players=4, personalities={"doctor": "cautious"})


def test_styles_are_listed_in_file_order():
    assert STYLES[:3] == ("aggressive", "cautious", "analytical") and len(STYLES) == 12


def test_no_chat_skips_the_mafia_chat():
    llm, clients = chooser(lambda name, kind, c: c[0])
    log = play_game(clients, seed=1, n_players=8, mafia_chat=False)
    assert log.night_messages == [] and log.config.mafia_chat is False
    assert all(r.tags["action"] != "mafia_chat" for r in llm.calls)
    assert all("mafia chat" not in r.prompt_text().lower() for r in llm.calls)
    assert any(a.action == "kill" for a in log.night_actions)


def test_no_chat_with_one_mafioso_plays_normally():
    _, clients = chooser(lambda name, kind, c: c[0])
    log = play_game(clients, seed=2, n_players=6, mafia_chat=False)
    assert log.outcome.winner in ("town", "mafia")


def test_default_games_record_no_treatment():
    _, clients = chooser(lambda name, kind, c: c[0])
    cfg = play_game(clients, seed=1, n_players=8).config
    assert cfg.personalities is None and cfg.mafia_chat is None
