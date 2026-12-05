from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from piano.config import COLS, EDUCATION_ORDER, TAB_FEATURES

JOB_PREFIX = f"{COLS['job_title']}="


@dataclass
class FeatureSet:
    X_tab: np.ndarray  # (n, k) standardized TAB_FEATURES, education encoded (+ job title if enabled)
    X_skills: np.ndarray  # (n, 10) standardized skills, columns in skill_order
    X_all: np.ndarray  # (n, k+10) = concat(X_tab, X_skills), for SVR / MLP
    y: np.ndarray  # (n,) float32 target in [0, 1] (NaN if the target column is absent)
    tab_names: list[str]
    skill_names: list[str]  # reflects the order used

    @property
    def feature_names(self) -> list[str]:
        """Column names of X_all."""
        return self.tab_names + self.skill_names


class Preprocessor:
    def __init__(self, skill_order: list[str] | None = None, include_job_title: bool = False):
        skills = list(COLS["skills"])
        if skill_order is None:
            skill_order = skills
        skill_order = list(skill_order)
        if sorted(skill_order) != sorted(skills) or len(set(skill_order)) != len(skills):
            raise ValueError(f"skill_order must be a permutation of {skills}, got {skill_order}")
        self.skill_order = skill_order
        self.include_job_title = include_job_title
        self._fitted = False

    @staticmethod
    def _encode_education(df: pd.DataFrame) -> np.ndarray:
        mapping = {level: i for i, level in enumerate(EDUCATION_ORDER)}
        codes = df[COLS["education"]].map(mapping)
        if codes.isna().any():
            bad = sorted(df.loc[codes.isna(), COLS["education"]].astype(str).unique())
            raise ValueError(f"Unknown education level(s) {bad}; expected {EDUCATION_ORDER}")
        return codes.to_numpy(dtype=np.float64)

    def _tab_raw(self, df: pd.DataFrame) -> np.ndarray:
        cols = []
        for name in TAB_FEATURES:
            if name == COLS["education"]:
                cols.append(self._encode_education(df))
            else:
                cols.append(df[name].to_numpy(dtype=np.float64))
        return np.column_stack(cols)

    def _jobs_raw(self, df: pd.DataFrame) -> np.ndarray:
        # Unseen titles become an all-zero row (before scaling).
        titles = df[COLS["job_title"]].astype(str).to_numpy()
        return (titles[:, None] == np.asarray(self.job_titles_)[None, :]).astype(np.float64)

    def fit(self, train_df: pd.DataFrame) -> "Preprocessor":
        """Fit scalers/encoders on ``train_df`` ONLY."""
        self.tab_scaler_ = StandardScaler().fit(self._tab_raw(train_df))
        self.skill_scaler_ = StandardScaler().fit(train_df[self.skill_order].to_numpy(dtype=np.float64))
        self.tab_names_ = list(TAB_FEATURES)
        if self.include_job_title:
            self.job_titles_ = sorted(train_df[COLS["job_title"]].astype(str).unique())
            self.job_scaler_ = StandardScaler().fit(self._jobs_raw(train_df))
            self.tab_names_ += [JOB_PREFIX + t for t in self.job_titles_]
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> FeatureSet:
        if not self._fitted:
            raise RuntimeError("Preprocessor.fit(train_df) must be called before transform().")
        X_tab = self.tab_scaler_.transform(self._tab_raw(df))
        if self.include_job_title:
            X_tab = np.concatenate([X_tab, self.job_scaler_.transform(self._jobs_raw(df))], axis=1)
        X_skills = self.skill_scaler_.transform(df[self.skill_order].to_numpy(dtype=np.float64))
        X_tab = X_tab.astype(np.float32)
        X_skills = X_skills.astype(np.float32)
        if COLS["target"] in df.columns:
            y = df[COLS["target"]].to_numpy(dtype=np.float32)
        else:
            y = np.full(len(df), np.nan, dtype=np.float32)
        return FeatureSet(
            X_tab=X_tab,
            X_skills=X_skills,
            X_all=np.concatenate([X_tab, X_skills], axis=1),
            y=y,
            tab_names=list(self.tab_names_),
            skill_names=list(self.skill_order),
        )

    def fit_transform(self, train_df: pd.DataFrame) -> FeatureSet:
        return self.fit(train_df).transform(train_df)
