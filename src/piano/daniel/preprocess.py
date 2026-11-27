# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
# STAND-IN implementation (written by Zoey). Replace with Daniel's real code; must pass tests/contract.
"""Training-only preprocessing for tabular and skill features."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from piano.config import COLS, EDUCATION_ORDER


@dataclass
class FeatureSet:
    X_tab: np.ndarray
    X_skills: np.ndarray
    X_all: np.ndarray
    y: np.ndarray
    tab_names: list[str]
    skill_names: list[str]


class Preprocessor:
    def __init__(self, skill_order: list[str] | None = None):
        self.skill_order = list(skill_order) if skill_order is not None else list(COLS["skills"])
        if sorted(self.skill_order) != sorted(COLS["skills"]):
            raise ValueError("skill_order must contain each of the 10 Skill columns exactly once")
        self.tab_scaler = StandardScaler()
        self.skill_scaler = StandardScaler()
        self.education_map = {name: index for index, name in enumerate(EDUCATION_ORDER)}
        self._fitted = False

    def fit(self, train_df) -> "Preprocessor":
        tab_values = self._tab_values(train_df)
        skill_values = train_df[self.skill_order].to_numpy(dtype=np.float32)
        self.tab_scaler.fit(tab_values)
        self.skill_scaler.fit(skill_values)
        self._fitted = True
        return self

    def transform(self, df) -> FeatureSet:
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before transform")
        tab_values = self._tab_values(df)
        skill_values = df[self.skill_order].to_numpy(dtype=np.float32)
        X_tab = self.tab_scaler.transform(tab_values).astype(np.float32)
        X_skills = self.skill_scaler.transform(skill_values).astype(np.float32)
        X_all = np.concatenate([X_tab, X_skills], axis=1)
        y = df[COLS["target"]].to_numpy(dtype=np.float32)
        tab_names = [
            COLS["salary"],
            COLS["experience"],
            COLS["education"],
            COLS["ai_exposure"],
            COLS["tech_growth"],
        ]
        return FeatureSet(
            X_tab=X_tab,
            X_skills=X_skills,
            X_all=X_all,
            y=y,
            tab_names=tab_names,
            skill_names=list(self.skill_order),
        )

    def _tab_values(self, df) -> np.ndarray:
        education = df[COLS["education"]].map(self.education_map)
        if education.isna().any():
            unknown = sorted(set(df.loc[education.isna(), COLS["education"]].tolist()))
            raise ValueError(f"Unknown education levels: {unknown}")
        values = np.column_stack([
            df[COLS["salary"]].to_numpy(dtype=np.float32),
            df[COLS["experience"]].to_numpy(dtype=np.float32),
            education.to_numpy(dtype=np.float32),
            df[COLS["ai_exposure"]].to_numpy(dtype=np.float32),
            df[COLS["tech_growth"]].to_numpy(dtype=np.float32),
        ])
        if not np.isfinite(values).all():
            raise ValueError("Tabular features contain non-finite values")
        return values
