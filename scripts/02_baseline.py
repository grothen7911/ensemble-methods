#!/usr/bin/env python3
"""
02_baseline.py  (version avec tuning de C)
------------------------------------------------
Pour chaque dataset :
  • effectue une recherche GridSearchCV sur le paramètre C
    de la régression logistique pénalisée L2 ;
  • calcule l'AUC moyenne (5-fold) du meilleur modèle ;
  • enregistre le meilleur C + l'AUC dans baseline_auc.json ;
  • ré-entraîne le modèle optimal sur tout le jeu et le
    sauvegarde en .pkl dans experiments/baseline/.
"""

import os
import sys
import json
import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# 1) ajouter la racine du projet au PYTHONPATH
# ---------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from src.prepdata import data_recovery, ALL_DATASETS       # noqa: E402

# ---------------------------------------------------------------------
# 2) dossiers de sortie
# ---------------------------------------------------------------------
OUT_DIR = "experiments/baseline"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------
# 3) grille d'hyper-paramètres
# ---------------------------------------------------------------------
PARAM_GRID = {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}

cv_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for ds in ALL_DATASETS:
    X, y = data_recovery(ds)

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, penalty="l2", solver="lbfgs")
    )

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=PARAM_GRID,
        cv=cv_outer,
        scoring="roc_auc",
        n_jobs=-1
    )

    grid.fit(X, y)
    best_auc   = grid.best_score_
    best_std   = grid.cv_results_["std_test_score"][grid.best_index_]
    best_C     = grid.best_params_["logisticregression__C"]

    # ré-entraîne le pipeline optimal sur tout le dataset
    best_model = grid.best_estimator_
    best_model.fit(X, y)
    dump(best_model, os.path.join(OUT_DIR, f"{ds}_logreg_C{best_C}.pkl"))

    results[ds] = {
        "best_C": best_C,
        "auc_mean": round(float(best_auc), 3),
        "auc_std":  round(float(best_std), 3)
    }
    print(f"{ds:12s}  AUC={best_auc:.3f} ± {best_std:.3f}  (C={best_C})")

# ---------------------------------------------------------------------
# 4) sauvegarde du récapitulatif JSON
# ---------------------------------------------------------------------
with open(os.path.join(OUT_DIR, "baseline_auc.json"), "w") as fp:
    json.dump(results, fp, indent=2)

print("→ résultats + modèles enregistrés dans", OUT_DIR)
