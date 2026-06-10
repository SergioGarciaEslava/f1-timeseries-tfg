"""Fase 6: tablas y graficos offline de evaluacion a partir de predicciones guardadas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.viz import style  # fija el backend Agg antes de importar pyplot

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.config import config
from src.train.artifact_paths import METRICS_CSV_FILE, PREDICTIONS_FILE
from src.utils import imprimir_fase

SUMMARY_TABLE_FILE = config.paths.evaluation_dir / "model_comparison.csv"
METRICS_PLOT_FILE = config.paths.evaluation_dir / "metrics_barplot.png"
SCATTER_PLOT_FILE = config.paths.evaluation_dir / "real_vs_predicted.png"
RESIDUAL_PLOT_FILE = config.paths.evaluation_dir / "residuals_histogram.png"

# Muestras de coche parado (Real ~ 0): el target y_delta_d_1s ~ 0 forma una
# franja vertical que ensucia el scatter. Se filtran SOLO en el grafico de
# dispersion (decision de presentacion); no se tocan metricas ni datos.
STATIONARY_THRESHOLD_M = 1.0


def crear_grafico_metricas(metrics: pd.DataFrame) -> None:
    """Crea graficos de barras para MAE, RMSE y R2 por modelo.

    Recibe:
        metrics: Tabla con metricas agregadas por modelo.

    Devuelve:
        No devuelve ningun valor.
    """
    labels = [style.short_label(m) for m in metrics["model"]]
    colors = style.bar_colors(metrics["model"])
    positions = np.arange(len(metrics))

    fig, axes = plt.subplots(1, 3, figsize=style.FIGSIZE_METRICS)

    for axis, column, axis_label in [
        (axes[0], "MAE", "Error (m)"),
        (axes[1], "RMSE", "Error (m)"),
    ]:
        bars = axis.bar(positions, metrics[column], color=colors)
        axis.set_title(column)
        axis.set_ylabel(axis_label)
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.set_ylim(0, metrics[column].max() * 1.18)
        style.annotate_bars(axis, bars, metrics[column], fmt="{:.2f}")

    # R2: eje recortado a la zona util + valor exacto sobre cada barra para que
    # se aprecien las diferencias entre modelos (todos saturan cerca de 1.0).
    r2_values = metrics["R2"]
    axis_r2 = axes[2]
    bars = axis_r2.bar(positions, r2_values, color=colors)
    lower = max(0.0, float(r2_values.min()) - 0.02)
    axis_r2.set_ylim(lower, 1.0 + (1.0 - lower) * 0.06)
    axis_r2.set_title("R²")
    axis_r2.set_ylabel("R²")
    axis_r2.set_xticks(positions)
    axis_r2.set_xticklabels(labels, rotation=30, ha="right")
    style.annotate_bars(axis_r2, bars, r2_values, fmt="{:.4f}")

    legend_handles = [
        Patch(color=style.COLOR_HIGHLIGHT, label="LightGBM (modelo final)"),
        Patch(color=style.COLOR_PRIMARY, label="Otros modelos"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper left")

    fig.tight_layout()
    style.finalize(fig, METRICS_PLOT_FILE)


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

    residuals = {
        model_name: predictions["y_true"] - predictions[f"y_pred_{model_name}"]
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
    ax.set_xlabel("Residuo = real − predicho (m)")
    ax.set_ylabel("Frecuencia (escala log)")
    ax.set_title("Distribución de residuos por modelo")
    ax.legend(title="Modelo", ncol=2)
    style.finalize(fig, RESIDUAL_PLOT_FILE)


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

    print(f"Saved table: {SUMMARY_TABLE_FILE}")
    print(f"Saved plot: {METRICS_PLOT_FILE}")
    print(f"Saved plot: {SCATTER_PLOT_FILE}")
    print(f"Saved plot: {RESIDUAL_PLOT_FILE}")


if __name__ == "__main__":
    ejecutar_evaluacion()
