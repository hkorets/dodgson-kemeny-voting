import random

import pytest

from voting import (
    condorcet_winner,
    dodgson_score,
    dodgson_score_ilp,
    dodgson_winners,
    kendall_tau_distance,
    kemeny_winners,
    pairwise_counts,
)


CYCLE = (
    ("A", "B", "C"),
    ("B", "C", "A"),
    ("C", "A", "B"),
)


def test_pairwise_counts_and_condorcet_winner():
    profile = (("A", "B", "C"), ("A", "C", "B"), ("B", "A", "C"))
    assert pairwise_counts(profile)["A"] == {"B": 2, "C": 3}
    assert condorcet_winner(profile) == "A"
    assert condorcet_winner(CYCLE) is None


def test_dodgson_cycle_has_three_tied_winners():
    result = dodgson_winners(CYCLE)
    assert result.scores == {"A": 1, "B": 1, "C": 1}
    assert result.winners == ("A", "B", "C")


def test_existing_condorcet_winner_has_zero_dodgson_score():
    profile = (("A", "B", "C"), ("A", "C", "B"), ("B", "A", "C"))
    assert dodgson_score(profile, "A").score == 0


def test_ilp_matches_brute_force_on_random_small_profiles():
    generator = random.Random(7)
    candidates = ("A", "B", "C", "D")
    for _ in range(5):
        profile = tuple(tuple(generator.sample(candidates, len(candidates))) for _ in range(5))
        for candidate in candidates:
            assert dodgson_score_ilp(profile, candidate).score == dodgson_score(profile, candidate).score


def test_kendall_tau_distance():
    assert kendall_tau_distance(("A", "B", "C"), ("A", "B", "C")) == 0
    assert kendall_tau_distance(("A", "B", "C"), ("C", "B", "A")) == 3
    with pytest.raises(ValueError):
        kendall_tau_distance(("A", "B"), ("A", "A", "B"))


def test_unanimous_kemeny_ranking():
    profile = (("A", "B", "C"),) * 3
    result = kemeny_winners(profile)
    assert result.rankings == (("A", "B", "C"),)
    assert result.winners == ("A",)
    assert result.score == 0
    assert result.checked == 6


def test_rejects_incomplete_ballots():
    with pytest.raises(ValueError):
        condorcet_winner((("A", "B"), ("A", "C")))
