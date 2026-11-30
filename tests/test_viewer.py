from __future__ import annotations

import json

from mafialab.web.viewer import PAGE, index


def test_index_lists_games_with_winner_and_skips_broken_logs(tmp_path):
    lineup = tmp_path / "players-4" / "M_a__D_b__V_c"
    lineup.mkdir(parents=True)
    outcome = {"winner": "town", "reason": "Charlie arrested on day 1"}
    (lineup / "seed-0001.json").write_text(json.dumps({"outcome": outcome}))
    (lineup / "seed-0002.json").write_text("{not json")
    (lineup / "seed-0001").mkdir()
    (lineup / "seed-0001" / "turns.json").write_text("{}")

    assert index(tmp_path) == [{"path": "players-4/M_a__D_b__V_c/seed-0001.json", **outcome}]
    assert PAGE.exists()


def test_index_finds_games_in_nested_folders(tmp_path):
    outcome = {"winner": "mafia", "reason": "x"}
    for sub in ("games/players-6/L", "cluster/experiments/chat/players-6/arm"):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "seed-0001.json").write_text(json.dumps({"outcome": outcome}))

    assert [g["path"] for g in index(tmp_path)] == [
        "cluster/experiments/chat/players-6/arm/seed-0001.json",
        "games/players-6/L/seed-0001.json",
    ]
