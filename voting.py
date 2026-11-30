"""Small exact implementations of Condorcet, Dodgson, and Kemeny voting."""

from dataclasses import dataclass
from itertools import permutations
from math import inf
from typing import Sequence


Ballot = tuple[str, ...]
Profile = tuple[Ballot, ...]


@dataclass(frozen=True)
class DodgsonScore:
    score: int
    shifts: tuple[int, ...]
    checked: int


@dataclass(frozen=True)
class DodgsonResult:
    winners: tuple[str, ...]
    scores: dict[str, int]
    checked: int


@dataclass(frozen=True)
class KemenyResult:
    winners: tuple[str, ...]
    rankings: tuple[Ballot, ...]
    score: int
    checked: int


def _validate_profile(profile: Sequence[Sequence[str]]) -> Profile:
    """Return an immutable profile and reject malformed elections."""
    if not profile:
        raise ValueError("The profile must contain at least one ballot.")

    normalized = tuple(tuple(ballot) for ballot in profile)
    candidates = normalized[0]
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError("Each ballot must rank every candidate exactly once.")

    candidate_set = set(candidates)
    if any(len(ballot) != len(candidates) or set(ballot) != candidate_set for ballot in normalized):
        raise ValueError("All ballots must rank the same candidates exactly once.")
    return normalized


def pairwise_counts(profile: Sequence[Sequence[str]]) -> dict[str, dict[str, int]]:
    """Count how many voters prefer each candidate to every opponent."""
    ballots = _validate_profile(profile)
    candidates = ballots[0]
    counts = {candidate: {opponent: 0 for opponent in candidates if opponent != candidate}
              for candidate in candidates}

    for ballot in ballots:
        position = {candidate: index for index, candidate in enumerate(ballot)}
        for candidate in candidates:
            for opponent in candidates:
                if candidate != opponent and position[candidate] < position[opponent]:
                    counts[candidate][opponent] += 1
    return counts


def condorcet_winner(profile: Sequence[Sequence[str]]) -> str | None:
    """Return the strict Condorcet winner, or None when one does not exist."""
    ballots = _validate_profile(profile)
    counts = pairwise_counts(ballots)
    majority = len(ballots) // 2 + 1
    for candidate, contests in counts.items():
        if all(support >= majority for support in contests.values()):
            return candidate
    return None


def _shift_ballot(ballot: Ballot, candidate: str, shift: int) -> Ballot:
    position = ballot.index(candidate)
    if not 0 <= shift <= position:
        raise ValueError("Invalid upward shift.")
    items = list(ballot)
    items.pop(position)
    items.insert(position - shift, candidate)
    return tuple(items)


def _shift_vectors(limits: tuple[int, ...], total: int, index: int = 0):
    """Yield shift vectors having exactly the requested total cost."""
    if index == len(limits):
        if total == 0:
            yield ()
        return

    remaining_capacity = sum(limits[index + 1:])
    start = max(0, total - remaining_capacity)
    stop = min(limits[index], total)
    for shift in range(start, stop + 1):
        for tail in _shift_vectors(limits, total - shift, index + 1):
            yield (shift,) + tail


def dodgson_score(profile: Sequence[Sequence[str]], candidate: str) -> DodgsonScore:
    """Find an exact Dodgson score by exhaustive upward-shift search."""
    ballots = _validate_profile(profile)
    if candidate not in ballots[0]:
        raise ValueError(f"Unknown candidate: {candidate}")

    counts = pairwise_counts(ballots)
    majority = len(ballots) // 2 + 1
    deficits = [max(0, majority - support) for support in counts[candidate].values()]
    lower_bound = sum(deficits)
    limits = tuple(ballot.index(candidate) for ballot in ballots)
    checked = 0

    for total in range(lower_bound, sum(limits) + 1):
        for shifts in _shift_vectors(limits, total):
            checked += 1
            shifted = tuple(
                _shift_ballot(ballot, candidate, shift)
                for ballot, shift in zip(ballots, shifts)
            )
            if condorcet_winner(shifted) == candidate:
                return DodgsonScore(total, shifts, checked)

    raise RuntimeError("No Dodgson score found.")


def dodgson_winners(profile: Sequence[Sequence[str]]) -> DodgsonResult:
    """Return all candidates with the minimum exact Dodgson score."""
    ballots = _validate_profile(profile)
    details = {candidate: dodgson_score(ballots, candidate) for candidate in ballots[0]}
    best = min(detail.score for detail in details.values())
    winners = tuple(candidate for candidate in ballots[0] if details[candidate].score == best)
    return DodgsonResult(
        winners=winners,
        scores={candidate: detail.score for candidate, detail in details.items()},
        checked=sum(detail.checked for detail in details.values()),
    )


def dodgson_score_ilp(profile: Sequence[Sequence[str]], candidate: str) -> DodgsonScore:
    """Find the exact Dodgson score with a binary integer linear program.

    One binary variable chooses how far to move the candidate upward in each
    ballot. SciPy is imported only when this optional method is used.
    """
    ballots = _validate_profile(profile)
    if candidate not in ballots[0]:
        raise ValueError(f"Unknown candidate: {candidate}")

    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
    except ImportError as error:
        raise ImportError("dodgson_score_ilp requires scipy") from error

    candidates = ballots[0]
    counts = pairwise_counts(ballots)
    majority = len(ballots) // 2 + 1
    deficits = {
        opponent: max(0, majority - counts[candidate][opponent])
        for opponent in candidates if opponent != candidate
    }
    if not any(deficits.values()):
        return DodgsonScore(0, (0,) * len(ballots), 0)

    variables: list[tuple[int, int]] = []
    for voter, ballot in enumerate(ballots):
        variables.extend((voter, shift) for shift in range(ballot.index(candidate) + 1))

    objective = np.array([shift for _, shift in variables], dtype=float)
    rows: list[list[float]] = []
    lower: list[float] = []
    upper: list[float] = []

    for voter in range(len(ballots)):
        rows.append([1.0 if variable_voter == voter else 0.0
                     for variable_voter, _ in variables])
        lower.append(1.0)
        upper.append(1.0)

    for opponent, deficit in deficits.items():
        if deficit == 0:
            continue
        row = []
        for voter, shift in variables:
            ballot = ballots[voter]
            candidate_position = ballot.index(candidate)
            crossed = ballot.index(opponent) >= candidate_position - shift
            crossed = crossed and ballot.index(opponent) < candidate_position
            row.append(float(crossed))
        rows.append(row)
        lower.append(float(deficit))
        upper.append(inf)

    result = milp(
        c=objective,
        integrality=np.ones(len(variables)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(np.array(rows), np.array(lower), np.array(upper)),
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"ILP solver failed: {result.message}")

    shifts = []
    for voter in range(len(ballots)):
        choices = [(shift, result.x[index]) for index, (variable_voter, shift) in enumerate(variables)
                   if variable_voter == voter]
        shifts.append(max(choices, key=lambda item: item[1])[0])
    checked = int(getattr(result, "mip_node_count", 0) or 0)
    return DodgsonScore(int(round(result.fun)), tuple(shifts), checked)


def dodgson_winners_ilp(profile: Sequence[Sequence[str]]) -> DodgsonResult:
    """Return Dodgson winners using the ILP score implementation."""
    ballots = _validate_profile(profile)
    details = {candidate: dodgson_score_ilp(ballots, candidate) for candidate in ballots[0]}
    best = min(detail.score for detail in details.values())
    winners = tuple(candidate for candidate in ballots[0] if details[candidate].score == best)
    return DodgsonResult(
        winners=winners,
        scores={candidate: detail.score for candidate, detail in details.items()},
        checked=sum(detail.checked for detail in details.values()),
    )


def kendall_tau_distance(first: Sequence[str], second: Sequence[str]) -> int:
    """Count candidate pairs ordered differently in two rankings."""
    first_tuple = tuple(first)
    second_tuple = tuple(second)
    if (
        len(first_tuple) != len(set(first_tuple))
        or len(second_tuple) != len(set(second_tuple))
        or len(first_tuple) != len(second_tuple)
        or set(first_tuple) != set(second_tuple)
    ):
        raise ValueError("Rankings must contain the same candidates exactly once.")

    second_position = {candidate: index for index, candidate in enumerate(second_tuple)}
    return sum(
        second_position[first_tuple[left]] > second_position[first_tuple[right]]
        for left in range(len(first_tuple))
        for right in range(left + 1, len(first_tuple))
    )


def kemeny_winners(profile: Sequence[Sequence[str]]) -> KemenyResult:
    """Enumerate all consensus rankings and return every Kemeny winner."""
    ballots = _validate_profile(profile)
    candidates = ballots[0]
    counts = pairwise_counts(ballots)
    best_score = inf
    best_rankings: list[Ballot] = []
    checked = 0

    for ranking in permutations(candidates):
        checked += 1
        score = sum(
            counts[ranking[right]][ranking[left]]
            for left in range(len(ranking))
            for right in range(left + 1, len(ranking))
        )
        if score < best_score:
            best_score = score
            best_rankings = [ranking]
        elif score == best_score:
            best_rankings.append(ranking)

    winner_set = {ranking[0] for ranking in best_rankings}
    winners = tuple(candidate for candidate in candidates if candidate in winner_set)
    return KemenyResult(winners, tuple(best_rankings), int(best_score), checked)
