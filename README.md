# Dodgson and Kemeny voting

Minimal exact implementations of the voting rules discussed in *Voting Schemes
for Which It Can Be Difficult to Tell Who Won the Election*.

- `voting.py` contains Condorcet, Dodgson brute-force, Dodgson ILP, and Kemeny.
- `experiments.ipynb` contains the examples and runtime experiments.
- `test_voting.py` contains small correctness tests.

The brute-force methods are intended for small elections. Candidate counts above
about eight quickly become expensive, which is the behavior studied in the paper.

## Run

```bash
python3 -m pip install -r requirements.txt
python3 -m pytest -q
```

Then open `experiments.ipynb` and run all cells.
