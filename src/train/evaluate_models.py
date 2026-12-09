"""Fase 6: tablas y graficos offline de evaluacion a partir de predicciones guardadas."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from src.train import plot_style as style  # fija el backend Agg antes de pyplot

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.config import config
from src.train.artifact_paths import (
    METRICS_CSV_FILE,
    PREDICTIONS_FILE,
    TRAIN_RESIDUALS_FILE,
)
from src.utils import imprimir_fase

SUMMARY_TABLE_FILE = config.paths.evaluation_dir / "model_comparison.csv"
MODEL_METADATA_FILE = config.paths.artifacts_dir / "models" / "model_metadata.json"
# Una figura independiente por metrica (peticion: verlas por separado y legibles).
METRIC_PLOT_SPECS = [
    ("MAE", "MAE", "Error (m)", "{:.2f}", False),
    ("MSE", "MSE", "Error (m²)", "{:.2f}", False),
    ("RMSE", "RMSE", "Error (m)", "{:.2f}", False),
    ("R2", "R²", "R²", "{:.4f}", True),
]
METRIC_PLOT_FILES = {
    column: config.paths.evaluation_dir / f"metrics_{column}.png"
    for column, *_ in METRIC_PLOT_SPECS
}
SCATTER_PLOT_FILE = config.paths.evaluation_dir / "real_vs_predicted.png"
RESIDUAL_PLOT_FILE = config.paths.evaluation_dir / "residuals_histogram.png"
TRAIN_RESIDUALS_PLOT_FILE = (
    config.paths.evaluation_dir / "residuals_train_histogram.png"
)

# Muestras de coche parado (Real ~ 0): el target y_delta_d_1s ~ 0 forma una
# franja vertical que ensucia el scatter. Se filtran SOLO en el grafico de
# dispersion (decision de presentacion); no se tocan metricas ni datos.
STATIONARY_THRESHOLD_M = 1.0


def _leer_modelo_final() -> str:
    """Lee el modelo seleccionado del metadata para resaltarlo en las figuras."""
    try:
        with open(MODEL_METADATA_FILE, encoding="utf-8") as file:
            return json.load(file).get("best_model_name", style.FINAL_MODEL_LABEL)
    except (OSError, json.JSONDecodeError):
        return style.FINAL_MODEL_LABEL


def crear_grafico_metricas(metrics: pd.DataFrame) -> None:
    """Crea una figura de barras independiente por metrica (MAE, MSE, RMSE, R2).

    Recibe:
        metrics: Tabla con metricas agregadas por modelo.

    Devuelve:
        No devuelve ningun valor.
    """
    final_label = _leer_modelo_final()
    labels = [style.short_label(m) for m in metrics["model"]]
    colors = style.bar_colors(metrics["model"], final_label)
    positions = np.arange(len(metrics))
    legend_handles = [
        Patch(
            color=style.COLOR_HIGHLIGHT,
            label=f"{style.short_label(final_label)} (modelo final)",
        ),
        Patch(color=style.COLOR_PRIMARY, label="Otros modelos"),
    ]

    for column, title, axis_label, fmt, is_r2 in METRIC_PLOT_SPECS:
        if column not in metrics.columns:
            continue
        values = metrics[column]
        fig, axis = plt.subplots(figsize=style.FIGSIZE_BAR)
        bars = axis.bar(positions, values, color=colors)
        axis.set_title(title)
        axis.set_ylabel(axis_label)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        if is_r2:
            # Eje recortado a la zona util: todos los modelos saturan cerca de 1.0.
            lower = max(0.0, float(values.min()) - 0.02)
            axis.set_ylim(lower, 1.0 + (1.0 - lower) * 0.08)
        else:
            axis.set_ylim(0, float(values.max()) * 1.18)
        style.annotate_bars(axis, bars, values, fmt=fmt)
        axis.legend(handles=legend_handles, loc="best")
        fig.tight_layout()
        style.finalize(fig, METRIC_PLOT_FILES[column])


def crear_grafico_dispersion(predictions: pd.DataFrame) -> None:
    """Crea un scatter real frente a predicho para cada modelo.

    Recibe:
        predictions: Tabla con predicciones y valores reales.

    Devuelve:
        No devuelve ningun valor.
    """
    pred_columns = [col for col in predictions.columns if col.startswith("y_pred_")]
    n_models = len(pred_columns)
    if n_models == 0:
        return

    # Se descartan las muestras de coche parado (Real ~ 0) para que la diagonal
    # quede limpia (decision de presentacion, ver STATIONARY_THRESHOLD_M).
    moving = predictions[predictions["y_true"] >= STATIONARY_THRESHOLD_M]
    if moving.empty:
        moving = predictions

    n_cols = min(3, n_models)
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.2 * n_cols, 4.2 * n_rows),
        squeeze=False,
    )

    upper_limit = float(np.nanpercentile(moving["y_true"], 99.9))

    for i, pred_col in enumerate(pred_columns):
        model_name = pred_col.replace("y_pred_", "")
        ax = axes[i // n_cols][i % n_cols]
        ax.scatter(
            moving["y_true"],
            moving[pred_col],
            s=4,
            alpha=0.15,
            color=style.COLOR_PRIMARY,
            edgecolors="none",
        )
        ax.plot(
            [0, upper_limit],
            [0, upper_limit],
            linestyle="--",
            color=style.COLOR_HIGHLIGHT,
            linewidth=1.2,
            label="y = x",
        )
        ax.set_xlim(0, upper_limit)
        ax.set_ylim(0, upper_limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(style.short_label(model_name))
        if i % n_cols == 0:
            ax.set_ylabel("Predicho (m)")
        if i // n_cols == n_rows - 1:
            ax.set_xlabel("Real (m)")

    for j in range(n_models, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")

    axes[0][0].legend(loc="upper left")
    fig.suptitle(
        "Predicho vs real por modelo (muestras de coche parado filtradas)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    style.finalize(fig, SCATTER_PLOT_FILE)


def crear_grafico_residuos(predictions: pd.DataFrame) -> None:
    """Crea histogramas de residuos para todos los modelos.

    Recibe:
        predictions: Tabla con predicciones y valores reales.

    Devuelve:
        No devuelve ningun valor.
    """
    pred_columns = [col for col in predictions.columns if col.startswith("y_pred_")]
    if not pred_columns:
        return

    available = [col.replace("y_pred_", "") for col in pred_columns]
    ordered_models = [m for m in style.MODEL_ORDER if m in available]
    ordered_models += [m for m in available if m not in ordered_models]

    # predicho - real: la convencion de signo de prediction_error y la memoria.
    residuals = {
        model_name: predictions[f"y_pred_{model_name}"] - predictions["y_true"]
        for model_name in ordered_models
    }

    all_values = np.concatenate([series.to_numpy() for series in residuals.values()])
    span = float(np.nanpercentile(np.abs(all_values), 99.5))
    bins = np.linspace(-span, span, 81)

    fig, ax = plt.subplots(figsize=style.FIGSIZE_HIST)
    # Histogramas tipo 'step' (sin relleno) en lugar de barras solidas
    # superpuestas, y eje Y logaritmico para ver las colas sin perder el centro.
    for model_name in ordered_models:
        ax.hist(
            residuals[model_name].clip(-span, span),
            bins=bins,
            histtype="step",
            linewidth=2.4 if style.is_final_model(model_name) else 1.3,
            color=style.model_color(model_name),
            label=style.short_label(model_name),
        )
    ax.axvline(0, color=style.COLOR_ZERO_LINE, linewidth=1)
    ax.set_yscale("log")
    ax.set_xlabel("Residuo = predicho − real (m)")
    ax.set_ylabel("Frecuencia (escala log)")
    ax.set_title("Distribución de residuos por modelo")
    ax.legend(title="Modelo", ncol=2)
    style.finalize(fig, RESIDUAL_PLOT_FILE)


def crear_grafico_residuos_train() -> None:
    """Histograma de los residuos de train (predicho - real) del modelo final.

    Recibe:
        Nada. Lee los residuos persistidos por la fase de entrenamiento.

    Devuelve:
        No devuelve ningun valor.
    """
    if not TRAIN_RESIDUALS_FILE.exists():
        print(f"Missing train residuals file: {TRAIN_RESIDUALS_FILE}. Skipping plot.")
        return

    residuals_df = pd.read_parquet(TRAIN_RESIDUALS_FILE)
    residuals = residuals_df["prediction_error"].to_numpy()
    source_split = (
        str(residuals_df["source_split"].iloc[0])
        if "source_split" in residuals_df.columns and not residuals_df.empty
        else "train"
    )

    # El panel lineal se centra en el grueso (percentil 99.5) y el panel
    # logaritmico abarca el rango completo para que la cola entera sea visible.
    span_bulk = float(np.percentile(np.abs(residuals), 99.5))
    span_full = float(np.max(np.abs(residuals)))
    bins_bulk = np.linspace(-span_bulk, span_bulk, 81)
    bins_full = np.linspace(-span_full, span_full, 81)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, log_scale, bins in (
        (axes[0], False, bins_bulk),
        (axes[1], True, bins_full),
    ):
        ax.hist(residuals, bins=bins, color=style.COLOR_HIGHLIGHT, alpha=0.75)
        ax.axvline(0, color=style.COLOR_ZERO_LINE, linewidth=1)
        ax.set_xlabel("Residuo = predicho − real (m)")
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylabel("Frecuencia (escala log)")
            ax.set_title("Colas en rango completo (escala logarítmica)")
        else:
            ax.set_ylabel("Frecuencia")
            ax.set_title("Grueso de la distribución (escala lineal)")

    stats_text = (
        f"sesgo = {skew(residuals):+.2f}\n"
        f"curtosis = {kurtosis(residuals):+.0f}\n"
        f"mediana = {np.median(residuals):+.2f} m\n"
        f"|residuo| ≤ 1 m: {np.mean(np.abs(residuals) <= 1.0) * 100:.1f}%\n"
        f"rango: [{residuals.min():+.0f}, {residuals.max():+.0f}] m"
    )
    axes[0].text(
        0.02,
        0.97,
        stats_text,
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor="#888888"),
    )

    titulo_origen = "calibración" if source_split == "calibration" else "entrenamiento"
    fig.suptitle(
        f"Distribución de residuos de {titulo_origen} (modelo final)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    style.finalize(fig, TRAIN_RESIDUALS_PLOT_FILE)
    print(f"Saved plot: {TRAIN_RESIDUALS_PLOT_FILE}")


def ejecutar_evaluacion() -> None:
    """Genera salidas de evaluacion offline a partir de los artefactos guardados.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 6 - OFFLINE EVALUATION")
    style.apply_style()

    if not METRICS_CSV_FILE.exists() or not PREDICTIONS_FILE.exists():
        print("Missing model results or prediction file. Run training first.")
        return

    metrics = pd.read_csv(METRICS_CSV_FILE).sort_values("RMSE")
    predictions = pd.read_parquet(PREDICTIONS_FILE)

    metrics.to_csv(SUMMARY_TABLE_FILE, index=False)

    crear_grafico_metricas(metrics)
    crear_grafico_dispersion(predictions)
    crear_grafico_residuos(predictions)
    crear_grafico_residuos_train()

    print(f"Saved table: {SUMMARY_TABLE_FILE}")
    for path in METRIC_PLOT_FILES.values():
        print(f"Saved plot: {path}")
    print(f"Saved plot: {SCATTER_PLOT_FILE}")
    print(f"Saved plot: {RESIDUAL_PLOT_FILE}")


if __name__ == "__main__":
    ejecutar_evaluacion()
