# notebooks/

Exploration only (repo_guidelines.md): import from `saf/`, never define reusable logic here, and
clear outputs before committing. Anything worth keeping moves into `saf/` or `analysis/`.

The former `data_getter.ipynb` was superseded by `data/scripts/data_getter.py` (same steps,
now on `saf.universe`, `saf.wrds` and `saf.returns`); it is in the git history.
