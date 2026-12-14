# Reproduction

Python 3.12, NumPy 2.4.6 and Matplotlib 3.10.9. Run from this directory in order. The saved CSV files allow the figures to be redrawn without recomputing ranks. Running the scripts replaces the corresponding results.

1. `python simulate.py` writes trials.csv. Each row records one mask and depth, including the count F, heavy count, generic and specialized nullities and C. Random seeds use [20261215, s, r, relative percentage, trial index].
2. `python figures.py` writes summary.csv, depth.pdf and phase.pdf. In summary.csv T=0 denotes an absent crossing. The field ratio is C_T divided by the minimum and is set to zero when T is absent. The Boolean small_budget only checks the finite inequality against min(r,n-r).
3. `python audit.py` writes certificate.csv and audit.json. It also recomputes selected ranks over the binary field using bit operations.
4. `python holdout.py` writes holdout.csv for additional rates and trial indices 100 through 114. Equality of lower and chosen certifies a single measurement.
5. `python complete.py` writes completion.json. True uses a random message, False uses independent random symbol observations. No Popov timings are computed.

All ranks use exact finite-field arithmetic. The raw grid uses trial indices 0 through 39. Use the separate source archive to compile the paper with two runs of pdflatex on main.tex.
