from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


MissingIndicatorMode = Literal["none", "all", "label_gap"]
ScalerMode = Literal["none", "robust", "standard"]
ImputeStrategy = Literal["median", "constant"]


def load_aps_csv(path: str) -> pd.DataFrame:
    """Load APS Scania CSV with the dataset-specific missing value marker."""
    return pd.read_csv(path, na_values=["na"])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    y = df["class"].map({"neg": 0, "pos": 1}).astype(int)
    x = df.drop(columns=["class"]).apply(pd.to_numeric, errors="coerce")
    return x, y


def label_missing_gap_columns(
    x: pd.DataFrame,
    y: pd.Series,
    min_gap: float = 0.10,
    min_missing_rate: float = 0.01,
) -> list[str]:
    """Select columns whose missingness differs meaningfully by class."""
    pos_rate = x[y == 1].isna().mean()
    neg_rate = x[y == 0].isna().mean()
    overall_rate = x.isna().mean()
    gaps = (pos_rate - neg_rate).abs()
    return gaps[(gaps >= min_gap) & (overall_rate >= min_missing_rate)].index.tolist()


@dataclass
class ColumnSelector(BaseEstimator, TransformerMixin):
    missing_threshold: float | None = 0.90

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None):
        missing_rate = x.isna().mean()
        if self.missing_threshold is None:
            self.columns_ = x.columns.tolist()
        else:
            self.columns_ = missing_rate[missing_rate < self.missing_threshold].index.tolist()
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return x.loc[:, self.columns_].copy()


@dataclass
class MissingIndicatorAdder(BaseEstimator, TransformerMixin):
    mode: MissingIndicatorMode = "none"
    label_gap_min: float = 0.10
    min_missing_rate: float = 0.01

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None):
        if self.mode == "none":
            self.indicator_columns_ = []
        elif self.mode == "all":
            self.indicator_columns_ = x.columns[x.isna().any()].tolist()
        elif self.mode == "label_gap":
            if y is None:
                raise ValueError("y is required when mode='label_gap'")
            self.indicator_columns_ = label_missing_gap_columns(
                x, y, min_gap=self.label_gap_min, min_missing_rate=self.min_missing_rate
            )
        else:
            raise ValueError(f"Unknown missing indicator mode: {self.mode}")
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        out = x.copy()
        for col in self.indicator_columns_:
            out[f"{col}_is_missing"] = out[col].isna().astype(np.int8)
        return out


@dataclass
class QuantileClipper(BaseEstimator, TransformerMixin):
    lower_quantile: float | None = None
    upper_quantile: float | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series | None = None):
        if self.lower_quantile is None or self.upper_quantile is None:
            self.lower_bounds_ = None
            self.upper_bounds_ = None
        else:
            self.lower_bounds_ = x.quantile(self.lower_quantile)
            self.upper_bounds_ = x.quantile(self.upper_quantile)
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        if self.lower_bounds_ is None or self.upper_bounds_ is None:
            return x
        return x.clip(lower=self.lower_bounds_, upper=self.upper_bounds_, axis=1)


def build_preprocessor(
    missing_threshold: float | None = 0.90,
    impute_strategy: ImputeStrategy = "median",
    missing_indicator: MissingIndicatorMode = "none",
    scaler: ScalerMode = "none",
    clipping: tuple[float, float] | None = None,
) -> Pipeline:
    imputer_fill_value = -999 if impute_strategy == "constant" else None
    steps: list[tuple[str, object]] = [
        ("columns", ColumnSelector(missing_threshold=missing_threshold)),
        ("missing_indicators", MissingIndicatorAdder(mode=missing_indicator)),
        (
            "clipper",
            QuantileClipper(
                lower_quantile=clipping[0] if clipping else None,
                upper_quantile=clipping[1] if clipping else None,
            ),
        ),
        (
            "imputer",
            SimpleImputer(strategy=impute_strategy, fill_value=imputer_fill_value),
        ),
    ]
    if scaler == "robust":
        steps.append(("scaler", RobustScaler()))
    elif scaler == "standard":
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)
