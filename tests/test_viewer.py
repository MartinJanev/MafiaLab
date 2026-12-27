from __future__ import annotations

import json
import shutil
import subprocess

import pytest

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


@pytest.mark.skipif(not shutil.which("node"), reason="needs node to run the page's script")
def test_lineup_folders_get_readable_names():
    names = {
        "M_ollama-a__Doc_ollama-b__D_ollama-b__V_ollama-b": "mafia a · everyone else b",
        "M_ollama-b__D_ollama-b__V_ollama-a": "villagers a · everyone else b",
        "M_ollama-a__Doc_ollama-a__D_ollama-a__V_ollama-a": "everyone a",
        "M_a+b__Doc_b__D_c__V_c+d": "mafia a, b · doctor b · detective c · villagers c, d",
        "M_a__Doc_a__D_b__V_b": "mafia a · doctor a · detective b · villagers b",
        "ollama-a__mafioso-cautious": "everyone a · cautious mafioso",
        "ollama-a__no-chat": "everyone a · no mafia chat",
    }
    sets = {
        "players-8": "8 players",
        "cluster/games-before-vote-fix/players-10": "10 players · cluster games before vote fix",
        "archive/players-4-scripted-night": "4 players · archive scripted night",
    }
    # the naming functions come before the page's state and touch no DOM
    code = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("let games")[0]
    code += f"""console.log(JSON.stringify([
        {json.dumps(list(names))}.map((d) => lineupLabel(d).replace(/<.?b>/g, "")),
        {json.dumps(list(sets))}.map(setLabel)]))"""
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout

    assert json.loads(out) == [list(names.values()), list(sets.values())]
