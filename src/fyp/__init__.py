"""FYP: self-supervised learning experiments (SimCLR on CIFAR-10 and friends).

Layout:
    configs/      training and evaluation settings (plain Python modules)
    data.py       dataset registry and transforms
    models.py     backbones and SSL model definitions
    utils.py      seeding and device helpers
    training/     one training script per SSL method (``fyp-train`` runs SimCLR)
    evaluation/   k-NN / linear-probe metrics and the ``fyp-eval`` command
"""
