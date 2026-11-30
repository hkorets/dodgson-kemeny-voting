# Dodgson and Kemeny voting

Minimal exact implementations of the voting rules discussed in *Voting Schemes
for Which It Can Be Difficult to Tell Who Won the Election*.

- `voting.py` contains Condorcet, Dodgson brute force, the aggregated ILP from
  equation (3.1), the X3C construction from Lemma 1, and Kemeny.
- `experiments.ipynb` contains controlled experiments with saved outputs and
  short analyses.
- `test_voting.py` checks small elections, ILP aggregation, and all four X3C
  reduction instances.

The brute-force methods are intended for small elections. The ILP groups identical
ballots into voter types, as in the paper. SciPy solves it with HiGHS rather than
Lenstra's fixed-dimension algorithm.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
```

Then open `experiments.ipynb` and run all cells.
