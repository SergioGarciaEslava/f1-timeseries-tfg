"""Fase 6: tablas y graficos offline de evaluacion a partir de predicciones guardadas."""

from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config
from src.utils import print_phase


METRICS_CSV_FILE = config.ARTIFACTS_DIR / "model_results.csv"
PREDICTIONS_FILE = config.ARTIFACTS_DIR / "test_predictions.parquet"
SUMMARY_TABLE_FILE = config.EVALUATION_DIR / "model_comparison.csv"
METRICS_PLOT_FILE = config.EVALUATION_DIR / "metrics_barplot.png"
SCATTER_PLOT_FILE = config.EVALUATION_DIR / "real_vs_predicted.png"
RESIDUAL_PLOT_FILE = config.EVALUATION_DIR / "residuals_histogram.png"


def make_metrics_plot(metrics: pd.DataFrame) -> None:
    """Crea graficos de barras simples para MAE, RMSE y R2."""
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


def make_scatter_plot(predictions: pd.DataFrame) -> None:
    """Crea un scatter real frente a predicho para cada modelo."""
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
        ax.plot([min_value, max_value], [min_value, max_value], color="red", linestyle="--")

        ax.set_title(model_name)
        ax.set_xlabel("Real")
        ax.set_ylabel("Predicho")

    plt.tight_layout()
    plt.savefig(SCATTER_PLOT_FILE, dpi=150)
    plt.close()


def make_residual_plot(predictions: pd.DataFrame) -> None:
    """Crea histogramas de residuos para todos los modelos."""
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


def run_evaluation() -> None:
    """Genera salidas de evaluacion offline a partir de los artefactos guardados."""
    print_phase("PHASE 6 - OFFLINE EVALUATION")

    if not METRICS_CSV_FILE.exists() or not PREDICTIONS_FILE.exists():
        print("Missing model results or prediction file. Run training first.")
        return

    metrics = pd.read_csv(METRICS_CSV_FILE).sort_values("RMSE")
    predictions = pd.read_parquet(PREDICTIONS_FILE)

    metrics.to_csv(SUMMARY_TABLE_FILE, index=False)

    make_metrics_plot(metrics)
    make_scatter_plot(predictions)
    make_residual_plot(predictions)

    print(f"Saved table: {SUMMARY_TABLE_FILE}")
    print(f"Saved plot: {METRICS_PLOT_FILE}")
    print(f"Saved plot: {SCATTER_PLOT_FILE}")
    print(f"Saved plot: {RESIDUAL_PLOT_FILE}")


if __name__ == "__main__":
    run_evaluation()
