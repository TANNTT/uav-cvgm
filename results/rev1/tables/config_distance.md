# Distance of selected configurations from the SPSA starting point

Euclidean distance in the normalized space of Table 1, mean over the 12 (fold, seed) units.

| Configurations | n | Mean distance to starting point |
|---|---|---|
| CVGM | 12 | 0.22 (SD 0.02) |
| Random search (E5) | 12 | 1.00 (SD 0.15) |
| TPE, 5 start-up trials (E6) | 12 | 1.27 (SD 0.19) |
| Optuna random sampling (TPE defaults, reference) | 12 | 1.30 (SD 0.18) |
| Uniformly drawn points | 100000 | 1.16 (SD 0.23) |
| Fixed policy (E4) | 1 | 0.78 |
