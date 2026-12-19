# Distance of selected configurations from the SPSA starting point

Euclidean distance in the normalized space of Table 1, mean over the 12 (fold, seed) units.
8-dim: all sampled parameters (as in tag rev1.2). 7-dim: the seven augmentation parameters only.
The learning rate lr0 was sampled but not used by the trainer (optimizer=auto), see results/rev1/README.md.

| Configurations | n | Mean distance, 8-dim sampled space | Mean distance, 7-dim augmentation space |
|---|---|---|---|
| CVGM | 12 | 0.22 (SD 0.02) | 0.21 (SD 0.02) |
| Random search (E5) | 12 | 1.00 (SD 0.15) | 0.97 (SD 0.14) |
| TPE, 5 start-up trials (E6) | 12 | 1.27 (SD 0.19) | 1.22 (SD 0.20) |
| Optuna random sampling (TPE defaults, reference) | 12 | 1.30 (SD 0.18) | 1.26 (SD 0.17) |
| Uniformly drawn points | 100000 | 1.16 (SD 0.23) | 1.12 (SD 0.24) |
| Fixed policy (E4) | 1 | 0.78 | 0.78 |
