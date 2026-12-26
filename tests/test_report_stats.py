import importlib.util

from mafialab import paths


def _stats():
    path = paths.repo_root() / "scripts" / "report_stats.py"
    spec = importlib.util.spec_from_file_location("report_stats", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shuffle_test_finds_a_row_that_always_wins_and_nothing_in_equal_rows():
    stats = _stats()
    always_first = [[[[1], [0], [0]] for _ in range(20)]]
    assert stats.shuffle_test(always_first, reps=500) < 0.01
    equal = [[[[1], [1], [1]] for _ in range(20)]]
    assert stats.shuffle_test(equal, reps=50) == 1.0


def test_random_play_ends_every_game_and_favors_the_mafia_at_eight():
    rates = _stats().random_play(200)
    assert list(rates) == [6, 8, 10, 12]
    assert 0.65 < rates[8] < 0.9


def test_mafiosos_who_vote_for_their_partner_help_the_town():
    stats = _stats()
    never, always = (stats.random_play(300, {8: rate})[8] for rate in (0.0, 1.0))
    assert never - always > 0.15
