"""Estilo compartido para figuras offline de entrenamiento e inspeccion."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLOR_PRIMARY = "#2563eb"
COLOR_HIGHLIGHT = "#dc2626"
COLOR_ANOMALY = "#dc2626"
COLOR_REFERENCE = "#0f766e"
COLOR_ZERO_LINE = "#374151"
CMAP_SEQUENTIAL = "inferno"

FIGSIZE_BAR = (8, 5)
FIGSIZE_HIST = (9, 5)
FIGSIZE_STACK = (12, 10)
FIGSIZE_STACK_SMALL = (12, 6)
FIGSIZE_TRACK = (8, 8)

MODEL_ORDER = [
    "LinearRegression",
    "DecisionTree",
    "RandomForest",
    "HistGradientBoostingRegressor",
    "XGBoost",
    "LightGBM",
]
FINAL_MODEL_LABEL = "LightGBM"

_SHORT_LABELS = {
    "LinearRegression": "Linear",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "HistGradientBoostingRegressor": "HistGB",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
}

_MODEL_COLORS = {
    "LinearRegression": "#64748b",
    "DecisionTree": "#9333ea",
    "RandomForest": "#0284c7",
    "HistGradientBoostingRegressor": "#16a34a",
    "XGBoost": "#f97316",
    "LightGBM": COLOR_HIGHLIGHT,
}


def apply_style() -> None:
    """Aplica parametros globales de Matplotlib para figuras legibles."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 160,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "font.size": 10,
            "legend.frameon": False,
        }
    )


def short_label(model_name: object) -> str:
    name = str(model_name)
    return _SHORT_LABELS.get(name, name)


def is_final_model(model_name: object, final_model: str = FINAL_MODEL_LABEL) -> bool:
    return str(model_name) == final_model


def model_color(model_name: object, final_model: str = FINAL_MODEL_LABEL) -> str:
    if is_final_model(model_name, final_model):
        return COLOR_HIGHLIGHT
    return _MODEL_COLORS.get(str(model_name), COLOR_PRIMARY)


def bar_colors(
    models: Iterable[object], final_model: str = FINAL_MODEL_LABEL
) -> list[str]:
    return [model_color(model, final_model) for model in models]


def annotate_bars(axis, bars, values, fmt: str = "{:.2f}") -> None:
    for bar, value in zip(bars, values):
        height = float(value)
        axis.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def finalize(figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)
