#!/usr/bin/env python3
"""
Sanity check : vérifie que la fonction data_recovery se charge
et imprime la taille + le taux de positifs du jeu 'pima'.
Ce script peut être lancé depuis n’importe où, même depuis scripts/.
"""

import os
import sys

# ------------------------------------------------------------------
# 1) Ajouter automatiquement la racine du projet au PYTHONPATH
#    (chemin = deux niveaux au-dessus de ce fichier)
# ------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(__file__, os.pardir, os.pardir))
if ROOT not in sys.path:
    sys.path.append(ROOT)

# ------------------------------------------------------------------
# 2) Import et exécution
# ------------------------------------------------------------------
from src.prepdata import data_recovery


def main() -> None:
    X, y = data_recovery("pima")
    print(f"✓ data_recovery: {X.shape}  positive rate: {y.mean():.3f}")


if __name__ == "__main__":
    main()
