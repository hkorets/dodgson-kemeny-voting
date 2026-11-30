"""Small exact implementations of Condorcet, Dodgson, and Kemeny voting."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from math import inf, prod
from typing import Sequence


Ballot = tuple[str, ...]
Profile = tuple[Ballot, ...]


@dataclass(frozen=True)
class DodgsonScore:
    score: int
    shifts: tuple[int, ...]
    states_checked: int = 0
    search_space: int = 0
    solver_nodes: int = 0
    variable_count: int = 0
    voter_types: int = 0


@dataclass(frozen=True)
class DodgsonResult:
    winners: tuple[str, ...]
    scores: dict[str, int]
    states_checked: int = 0
    search_space: int = 0
    solver_nodes: int = 0
    variable_count: int = 0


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
    states_checked = 0
    search_space = prod(limit + 1 for limit in limits)

    for total in range(lower_bound, sum(limits) + 1):
        for shifts in _shift_vectors(limits, total):
            states_checked += 1
            shifted = tuple(
                _shift_ballot(ballot, candidate, shift)
                for ballot, shift in zip(ballots, shifts)
            )
            if condorcet_winner(shifted) == candidate:
                return DodgsonScore(
                    score=total,
                    shifts=shifts,
                    states_checked=states_checked,
                    search_space=search_space,
                )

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
        states_checked=sum(detail.states_checked for detail in details.values()),
        search_space=sum(detail.search_space for detail in details.values()),
    )


def dodgson_score_ilp(profile: Sequence[Sequence[str]], candidate: str) -> DodgsonScore:
    """Find the exact Dodgson score with the paper's aggregated ILP (3.1).

    Identical ballots are grouped into voter types. Integer variable x[i, j]
    counts how many voters of type i move the candidate upward by j positions.
    SciPy/HiGHS solves the model; it is not an implementation of Lenstra's
    fixed-dimension algorithm used for the paper's polynomial-time argument.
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
    voter_types = tuple(Counter(ballots).items())
    variables = [
        (type_index, shift)
        for type_index, (ballot, _) in enumerate(voter_types)
        for shift in range(ballot.index(candidate) + 1)
    ]
    if not any(deficits.values()):
        return DodgsonScore(
            score=0,
            shifts=(0,) * len(ballots),
            variable_count=len(variables),
            voter_types=len(voter_types),
        )

    objective = np.array([shift for _, shift in variables], dtype=float)
    rows: list[list[float]] = []
    lower: list[float] = []
    upper: list[float] = []

    for type_index, (_, type_count) in enumerate(voter_types):
        rows.append([
            1.0 if variable_type == type_index else 0.0
            for variable_type, _ in variables
        ])
        lower.append(float(type_count))
        upper.append(float(type_count))

    for opponent, deficit in deficits.items():
        if deficit == 0:
            continue
        row = []
        for type_index, shift in variables:
            ballot = voter_types[type_index][0]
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
        bounds=Bounds(
            np.zeros(len(variables)),
            np.array([voter_types[type_index][1] for type_index, _ in variables]),
        ),
        constraints=LinearConstraint(np.array(rows), np.array(lower), np.array(upper)),
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"ILP solver failed: {result.message}")

    shifts_by_type: dict[Ballot, list[int]] = {}
    for type_index, (ballot, _) in enumerate(voter_types):
        assigned: list[int] = []
        for variable_index, (variable_type, shift) in enumerate(variables):
            if variable_type == type_index:
                assigned.extend([shift] * int(round(result.x[variable_index])))
        shifts_by_type[ballot] = assigned

    shifts = tuple(shifts_by_type[ballot].pop() for ballot in ballots)
    return DodgsonScore(
        score=int(round(result.fun)),
        shifts=shifts,
        solver_nodes=int(getattr(result, "mip_node_count", 0) or 0),
        variable_count=len(variables),
        voter_types=len(voter_types),
    )


def dodgson_winners_ilp(profile: Sequence[Sequence[str]]) -> DodgsonResult:
    """Return Dodgson winners using the ILP score implementation."""
    ballots = _validate_profile(profile)
    details = {candidate: dodgson_score_ilp(ballots, candidate) for candidate in ballots[0]}
    best = min(detail.score for detail in details.values())
    winners = tuple(candidate for candidate in ballots[0] if details[candidate].score == best)
    return DodgsonResult(
        winners=winners,
        scores={candidate: detail.score for candidate, detail in details.items()},
        solver_nodes=sum(detail.solver_nodes for detail in details.values()),
        variable_count=sum(detail.variable_count for detail in details.values()),
    )


def x3c_dodgson_profile(
    elements: Sequence[str],
    subsets: Sequence[Sequence[str]],
) -> Profile:
    """Build the Dodgson Score election from the X3C reduction in Lemma 1.

    Every element must occur in at least one three-element subset. Candidate
    ``c`` has score at most ``4 * len(elements) / 3`` exactly when the X3C
    instance has an exact cover.
    """
    base = tuple(str(element) for element in elements)
    triples = tuple(tuple(str(element) for element in subset) for subset in subsets)
    if not base or len(base) % 3 != 0 or len(set(base)) != len(base):
        raise ValueError("X3C requires a set of 3q distinct elements.")
    if any(len(triple) != 3 or len(set(triple)) != 3 for triple in triples):
        raise ValueError("Every X3C subset must contain three distinct elements.")
    if any(element not in base for triple in triples for element in triple):
        raise ValueError("Every subset element must belong to the base set.")

    occurrences = Counter(element for triple in triples for element in triple)
    if any(occurrences[element] == 0 for element in base):
        raise ValueError("Every base element must occur in at least one subset.")

    b_candidates = tuple(f"b:{element}" for element in base)
    f_candidates = tuple(f"f:{element}" for element in base)
    s_candidates = tuple(f"s:{index}" for index in range(len(triples)))
    candidates = b_candidates + f_candidates + s_candidates + ("c",)

    def ballot_with_prefix(prefix: Sequence[str]) -> Ballot:
        return tuple(prefix) + tuple(candidate for candidate in candidates if candidate not in prefix)

    ballots: list[Ballot] = []
    for index, triple in enumerate(triples):
        prefix = tuple(f"b:{element}" for element in triple) + (f"s:{index}", "c")
        ballots.append(ballot_with_prefix(prefix))

    maximum_occurrences = max(occurrences.values())
    for element in base:
        prefix = (f"b:{element}", f"f:{element}", "c")
        ballots.extend(
            ballot_with_prefix(prefix)
            for _ in range(maximum_occurrences - occurrences[element])
        )

    incremental_count = len(ballots) - 2 * maximum_occurrences + 1
    if incremental_count < 0:
        raise ValueError("This X3C instance does not yield valid incremental padding.")
    incremental_prefix = b_candidates + f_candidates + ("c",)
    ballots.extend(
        ballot_with_prefix(incremental_prefix)
        for _ in range(incremental_count)
    )
    return tuple(ballots)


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
