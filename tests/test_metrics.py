from mafialab.experiments import arm_dir, run
from mafialab.game.log import DayResult, Message, NightAction, Player, Vote, load_game
from mafialab.metrics import (
    arm_table,
    detective_found,
    detective_reveals,
    doctor_guards_detective,
    doctor_saves,
    doctor_self,
    found_arrested,
    found_backfired,
    mafia_arrested_day1,
    mafia_day_agreement,
    mafia_night_agreement,
    mafia_survival,
    reveal_arrests,
    reveal_killed,
    tournament_tables,
    town_split,
    villager_follows,
    vote_accuracy,
)


def _game(tmp_path, monkeypatch):
    # a real saved game whose players, votes, night actions and arrests are replaced by a
    # hand-written story, so every count below is known
    monkeypatch.setenv("MAFIALAB_CACHE_DIR", str(tmp_path / "cache"))
    run(
        "chat",
        {"chat": {"players": 8, "games": 1, "models": ["fake"]}},
        tmp_path,
        echo=lambda s: None,
    )
    log = load_game(arm_dir(tmp_path, "chat", 8, "fake", "chat") / "seed-0001.json")
    roles = {
        "M1": "mafioso",
        "M2": "mafioso",
        "Det": "detective",
        "Doc": "doctor",
        "V1": "villager",
    }
    players = [
        Player(name=n, role=r, model="b" if n == "V1" else "a", alive_at_start_of_day=True)
        for n, r in roles.items()
    ]

    def night(n, actor, action, target, result=None, fallback=False):
        return NightAction(
            night=n, actor=actor, action=action, target=target, result=result, fallback=fallback
        )

    def vote(day, voter, target, fallback=False):
        return Vote(day=day, voter=voter, target=target, parse_ok=True, fallback=fallback)

    actions = [
        night(1, "Det", "investigate", "M1", "mafioso"),
        night(1, "Doc", "protect", "V1"),
        night(1, "M1", "kill", "V1", "saved"),
        night(1, "M2", "kill", "V1", "saved"),
        night(2, "Det", "investigate", "V1", "villager"),
        night(2, "Doc", "protect", "Doc"),
        night(2, "M1", "kill", "Det", "killed"),
        night(2, "M2", "kill", "Doc", "killed", fallback=True),
        night(3, "M2", "kill", "Doc", "killed"),
        night(3, "M1", "kill", "V1", "killed"),
    ]
    votes = [
        vote(1, "Det", "M1"),
        vote(1, "Doc", "M1"),
        vote(1, "V1", "M2"),
        vote(1, "M1", "Doc"),
        vote(1, "M2", "Doc"),
        vote(2, "Doc", "V1"),
        vote(2, "V1", "M2", fallback=True),
        vote(2, "M2", "Doc"),
        vote(2, "M1", "V1"),
    ]
    days = [
        DayResult(
            day=1,
            tally={},
            tied_candidates=[],
            tie_break=False,
            arrested="M1",
            arrested_role="mafioso",
        ),
    ]
    return log.model_copy(
        update={"players": players, "night_actions": actions, "votes": votes, "day_results": days}
    )


def test_metrics_count_the_hand_written_game(tmp_path, monkeypatch):
    g = [_game(tmp_path, monkeypatch)]
    # town votes, the fallback left out: Det->M1, Doc->M1, V1->M2 hit; Doc->V1 misses
    assert vote_accuracy(g) == (3, 4)
    assert vote_accuracy(g, roles=("villager",)) == (1, 1)
    assert vote_accuracy(g, model="a") == (2, 3)
    assert detective_found(g) == (1, 2)
    # M1, found on night 1, is arrested on day 1, before the detective
    assert found_arrested(g) == (1, 1) and found_backfired(g) == (0, 1)
    assert doctor_saves(g) == (1, 2)
    assert mafia_survival(g) == (1, 2)
    # day 1 both on Doc, day 2 split; night 1 agree, night 2 has one real pick, night 3 splits
    assert mafia_day_agreement(g) == (1, 2)
    assert mafia_night_agreement(g) == (1, 2)
    assert mafia_night_agreement(g, model="b") == (0, 0)


def test_backfire_when_the_detective_is_arrested_first(tmp_path, monkeypatch):
    log = _game(tmp_path, monkeypatch)
    log.day_results = [
        DayResult(
            day=1,
            tally={},
            tied_candidates=[],
            tie_break=False,
            arrested="Det",
            arrested_role="detective",
        ),
    ]
    assert found_arrested([log]) == (0, 1) and found_backfired([log]) == (1, 1)


def test_tables_render(tmp_path, monkeypatch):
    log = _game(tmp_path, monkeypatch)
    text = arm_table([("arm", [log]), ("empty", [])])
    assert "vote accuracy" in text and "3/4 75%" in text
    assert text.splitlines()[-1].split()[1] == "-"
    tables = tournament_tables(tmp_path, ["fake"], ["fake"], 8)
    assert "doctor saves (protect lineups" in tables


def test_reveal_doctor_and_follow_metrics(tmp_path, monkeypatch):
    log = _game(tmp_path, monkeypatch)

    def say(day, position, speaker, text):
        return Message(
            day=day,
            round=1,
            position=position,
            speaker=speaker,
            text=text,
            silent=False,
            parse_ok=True,
        )

    log.messages = [
        say(1, 1, "Det", "I am the detective and M1 is mafia."),
        say(1, 2, "V1", "Hmm."),
        say(1, 3, "Doc", "Agreed, M1."),
        say(2, 1, "Doc", "V1 is odd."),
        say(2, 2, "V1", "No."),
    ]
    g = [log]
    # Det claims on day 1, M1 (found night 1) is arrested that day, Det is killed night 2
    assert detective_reveals(g) == (1, 1)
    assert reveal_arrests(g) == (1, 1) and reveal_killed(g) == (1, 1)
    # Doc guards V1, then itself; on night 2 the revealed Det is alive and not guarded
    assert doctor_self(g) == (1, 2) and doctor_guards_detective(g) == (0, 1)
    # day 1: V1 speaks after Det, who named M1, but votes M2; the day 2 vote is a fallback
    assert villager_follows(g) == (0, 1)
    assert mafia_arrested_day1(g) == (1, 2)
    # day 1 town votes M1, M1, M2: a majority; day 2 has one real town vote
    assert town_split(g) == (0, 1)
