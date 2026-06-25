"""CVGM-driven cross-geographical UAV traffic detection framework.

Reference implementation for the paper:
    "Enhancing Cross-Geographical Generalization in UAV Traffic Monitoring
     via CVGM-Driven Hyperparameter and Augmentation Ablation"

Package layout:
    data/      dataset preparation -> unified-taxonomy YOLO datasets
    losses/    Tversky-Focal Loss, Progressive Loss Balancing
    modules/   STAL (shift-adaptive), MC-Dropout blocks, local photometric norm
    optim/     MuSGD optimizer, MuSGD-aware hypergradient estimator
    cvgm/      bi-level CVGM outer loop (Algorithm 1)
    train/     inner-loop training wrapper (Algorithm 2)
    eval/      mAP / AP_S,M,L metrics, Wilcoxon significance test
    utils/     seeding, logging, config loading
"""

__version__ = "0.1.0"
