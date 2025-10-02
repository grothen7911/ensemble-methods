#!/usr/bin/env python3
"""
01_meta.py
----------
Construit un tableau récapitulatif des jeux de données :
nombre d’exemples, de variables et taux de la classe positive.
Écrit experiments/meta_datasets.csv
"""

import os
import sys
import csv
import numpy as np

# ------------------------------------------------------------------
# 1) Ajouter automatiquement la racine du projet au PYTHONPATH
# ------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# ------------------------------------------------------------------
# 2) Imports internes maintenant accessibles
# ------------------------------------------------------------------
from src.prepdata import data_recovery, ALL_DATASETS   # noqa: E402

# ------------------------------------------------------------------
# 3) Construction du CSV méta-données
# ------------------------------------------------------------------
OUT = os.path.join("experiments", "meta_datasets.csv")
os.makedirs("experiments", exist_ok=True)

with open(OUT, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["dataset", "n_samples", "n_features", "pos_rate"])
    for name in ALL_DATASETS:
        X, y = data_recovery(name)
        writer.writerow([name, X.shape[0], X.shape[1],
                         round(float(np.mean(y)), 3)])

print(f"→ écrit : {OUT}")
