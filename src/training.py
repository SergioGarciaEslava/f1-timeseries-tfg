import sklearn as sk
import xgboost as xgb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

df_model = pd.read_csv(
    "/home/sergio/TFG/f1-timeseries-tfg/data/processed/2023_Spain_Q_VER.csv"
)


def _preprocesar_datos(df_model):
    # Eliminar columnas no relevantes y sacar dummies de las categóricas
    df_model = df_model.drop(columns=["LapUID"])
    df_model = pd.get_dummies(
        df_model,
        columns=["Compound", "Brake", "Team", "FreshTyre", "Driver", "Rainfall"],
        drop_first=True,
        dtype=int,
    )
    return df_model


"""def _eliminar_features_innecesarias(df_model, plot=True):
    # 1. Filtramos solo las columnas numéricas para que la función matemática .corr() no explote
    df_model2 = df_model.drop(columns=["y_delta_d_1s", "LapNumber"])  # Estas dos columnas no las queremos comparar, porque una es el target y la otra es un identificador de vuelta
    columnas_numericas = df_model2.select_dtypes(include=[np.number])

    # 2. Calculamos la matriz de correlación absoluta entre todas las variables
    correlation_matrix = columnas_numericas.corr().abs()

    # 3. Dibujamos el Heatmap ANTES de borrar nada
    if plot:
        # Creamos el lienzo (lienzo grande de 10x8 pulgadas)
        fig, ax = plt.subplots(figsize=(10, 8))

        # Generamos el mapa de calor (rojo oscuro para las repetidas)
        sns.heatmap(
            correlation_matrix,
            cmap="Reds",
            vmin=0,
            vmax=1,
            xticklabels=False,
            yticklabels=False,
            ax=ax,
        )

        ax.set_title("Matriz de Correlación - Telemetría F1")
        plt.tight_layout()

        # Opciones para visualizarlo en tu script:
        plt.savefig(
            "mapa_correlaciones_previo.png"
        )  # Lo guarda como imagen en tu carpeta
        # plt.show()  # Descomenta esto si prefieres que se abra una ventana emergente en tu PC

    # 4. Cortamos la matriz por la diagonal superior para no comparar "A con B" y luego "B con A"
    upper_triangle = correlation_matrix.where(
        np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool)
    )

    # 5. Buscamos qué columnas tienen una correlación mayor al 95% (0.95)
    highly_correlated_columns = [
        col for col in upper_triangle.columns if any(upper_triangle[col] > 0.95)
    ]

    print(f"Borrando {len(highly_correlated_columns)} columnas redundantes:")
    print(highly_correlated_columns)

    # 6. Eliminamos la basura del dataframe original (el que sigue conservando las columnas de texto útiles)
    df_model = df_model.drop(columns=highly_correlated_columns)

    return df_model"""


def _train_test_split_by_laps(df_model):
    # Dividir los datos en conjuntos de entrenamiento y prueba basados en las vueltas

    target = "y_delta_d_1s"
    y = df_model[target].astype(float)
    X = df_model.drop(columns=[target]).copy()

    laps_sorted = sorted(df_model["LapNumber"].unique())
    laps_sorted_train = laps_sorted[:10]
    laps_sorted_test = laps_sorted[10:]

    df_train_mask = df_model["LapNumber"].isin(laps_sorted_train)
    df_test_mask = df_model["LapNumber"].isin(laps_sorted_test)

    X_train = X.loc[df_train_mask]
    y_train = y.loc[df_train_mask]
    X_test = X.loc[df_test_mask]
    y_test = y.loc[df_test_mask]

    return X_train, X_test, y_train, y_test


def _escalar_features(X_train, X_test):
    # Aplicar escalasdor a las características numéricas
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


def entrenar_modelo(X_train_scaled, y_train):
    # Entrenar el modelo XGBoost
    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train, verbose=False)
    return model


def evaluar_modelo(model, X_test_scaled, y_test):
    # Evaluar el modelo en el conjunto de prueba
    y_pred = model.predict(X_test_scaled)
    mse = sk.metrics.mean_squared_error(y_test, y_pred)
    mae = sk.metrics.mean_absolute_error(y_test, y_pred)
    r2 = sk.metrics.r2_score(y_test, y_pred)
    print(f"Mean Squared Error: {mse:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    print(f"R^2 Score: {r2:.4f}")


def main_training(df_model):
    df_model = _preprocesar_datos(df_model)
    X_train, X_test, y_train, y_test = _train_test_split_by_laps(df_model)
    X_train_scaled, X_test_scaled = _escalar_features(X_train, X_test)
    model = entrenar_modelo(X_train_scaled, y_train)
    evaluar_modelo(model, X_test_scaled, y_test)
