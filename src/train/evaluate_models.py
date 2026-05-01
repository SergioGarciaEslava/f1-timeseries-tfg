"""Fase 6: tablas y graficos offline de evaluacion a partir de predicciones guardadas."""

from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import config
from src.utils import imprimir_fase

METRICS_CSV_FILE = config.paths.evaluation_dir / "model_results.csv"
PREDICTIONS_FILE = config.paths.artifacts_dir / "test_predictions.parquet"
SUMMARY_TABLE_FILE = config.paths.evaluation_dir / "model_comparison.csv"
METRICS_PLOT_FILE = config.paths.evaluation_dir / "metrics_barplot.png"
SCATTER_PLOT_FILE = config.paths.evaluation_dir / "real_vs_predicted.png"
RESIDUAL_PLOT_FILE = config.paths.evaluation_dir / "residuals_histogram.png"


def crear_grafico_metricas(metrics: pd.DataFrame) -> None:
    """Crea graficos de barras simples para MAE, RMSE y R2.

    Recibe:
        metrics: Tabla con metricas agregadas por modelo.

    Devuelve:
        No devuelve ningun valor.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    sns.barplot(
        data=metrics,
        x="model",
        y="MAE",
        hue="model",
        legend=False,
        ax=axes[0],
        palette="Blues_d",
    )
    axes[0].set_title("MAE")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=metrics,
        x="model",
        y="RMSE",
        hue="model",
        legend=False,
        ax=axes[1],
        palette="Greens_d",
    )
    axes[1].set_title("RMSE")
    axes[1].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=metrics,
        x="model",
        y="R2",
        hue="model",
        legend=False,
        ax=axes[2],
        palette="Oranges_d",
    )
    axes[2].set_title("R2")
    axes[2].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(METRICS_PLOT_FILE, dpi=150)
    plt.close()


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

    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4), squeeze=False)

    for i, pred_col in enumerate(pred_columns):
        model_name = pred_col.replace("y_pred_", "")
        ax = axes[0, i]
        ax.scatter(predictions["y_true"], predictions[pred_col], alpha=0.2)

        min_value = min(predictions["y_true"].min(), predictions[pred_col].min())
        max_value = max(predictions["y_true"].max(), predictions[pred_col].max())
        ax.plot(
            [min_value, max_value], [min_value, max_value], color="red", linestyle="--"
        )

        ax.set_title(model_name)
        ax.set_xlabel("Real")
        ax.set_ylabel("Predicho")

    plt.tight_layout()
    plt.savefig(SCATTER_PLOT_FILE, dpi=150)
    plt.close()


def crear_grafico_residuos(predictions: pd.DataFrame) -> None:
    """Crea histogramas de residuos para todos los modelos.

    Recibe:
        predictions: Tabla con predicciones y valores reales.

    Devuelve:
        No devuelve ningun valor.
    """
    residual_data = []

    for pred_col in [col for col in predictions.columns if col.startswith("y_pred_")]:
        model_name = pred_col.replace("y_pred_", "")
        residuals = predictions["y_true"] - predictions[pred_col]

        frame = pd.DataFrame(
            {
                "model": model_name,
                "residual": residuals,
            }
        )
        residual_data.append(frame)

    if not residual_data:
        return

    all_residuals = pd.concat(residual_data, ignore_index=True)

    plt.figure(figsize=(10, 5))
    sns.histplot(
        data=all_residuals,
        x="residual",
        hue="model",
        bins=60,
        kde=True,
        alpha=0.35,
        element="step",
    )
    plt.title("Distribucion de residuos")
    plt.tight_layout()
    plt.savefig(RESIDUAL_PLOT_FILE, dpi=150)
    plt.close()


def ejecutar_evaluacion() -> None:
    """Genera salidas de evaluacion offline a partir de los artefactos guardados.

    Recibe:
        Nada. La funcion usa la configuracion global o el estado del modulo si lo necesita.

    Devuelve:
        No devuelve ningun valor.
    """
    imprimir_fase("PHASE 6 - OFFLINE EVALUATION")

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
