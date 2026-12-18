"""Simulateur de dérive : fabrique un lot « de production » artificiellement décalé.

Deux mécanismes, contrôlés par une intensité entre 0 (aucun changement) et 1 (changement fort) :
- variables numériques : décalage gaussien de ``intensité × écart-type`` (+ bruit) ;
- variables catégorielles : une part ``intensité`` des lignes bascule vers une autre modalité.

La graine fixe rend chaque simulation reproductible (même entrée → même lot).
"""

import numpy as np
import pandas as pd


class DriftSimulator:
    """Injecte une dérive contrôlée dans une copie d'un DataFrame.

    Args:
        numeric_columns: Variables numériques à décaler.
        categorical_columns: Variables catégorielles dont on change les proportions.
        seed: Graine du générateur aléatoire.
    """

    def __init__(
        self, numeric_columns: list[str], categorical_columns: list[str], seed: int = 42
    ) -> None:
        """Mémorise les variables à décaler et la graine (voir les Args de la classe)."""
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.seed = seed

    def simulate(self, df: pd.DataFrame, intensity: float) -> pd.DataFrame:
        """Renvoie une copie de ``df`` avec une dérive d'intensité donnée.

        Args:
            df: Données de départ (non modifiées).
            intensity: Force de la dérive, entre 0 et 1.

        Returns:
            Le lot dérivé, avec les mêmes colonnes et les mêmes types.

        Raises:
            ValueError: Si ``intensity`` n'est pas entre 0 et 1.
        """
        if not 0 <= intensity <= 1:
            raise ValueError(f"intensity doit être entre 0 et 1, reçu : {intensity}")
        rng = np.random.default_rng(self.seed)
        drifted = df.copy()

        for col in self.numeric_columns:
            values = drifted[col].astype(float)
            std = values.std() or 1.0
            shifted = values + intensity * std + rng.normal(0, 0.1 * std, size=len(values))
            if pd.api.types.is_integer_dtype(df[col]):
                shifted = shifted.round().clip(lower=0)
            drifted[col] = shifted.astype(df[col].dtype)

        for col in self.categorical_columns:
            categories = df[col].value_counts()
            if len(categories) < 2:
                continue
            # modalité la plus rare : le changement de proportions est bien visible
            target = categories.index[-1]
            mask = rng.random(len(drifted)) < intensity
            drifted.loc[mask, col] = target

        return drifted
