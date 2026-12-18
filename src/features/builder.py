from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = range(1, 9)
N_LAGS = 8  # lags 0..7 de casos


def build(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.set_index("data_iniSE").sort_index().asfreq("7D")

    n_gaps = int(df["casos_est"].isna().sum())
    if n_gaps:
        print(f"Aviso: {n_gaps} semana(s) ausente(s); interpolando até 2 semanas seguidas.")
    for col in ["casos_est", "tempmed", "umidmed", "p_rt1"]:
        df[col] = df[col].interpolate(limit=2)

    y = np.log1p(df["casos_est"])
    X = pd.DataFrame(index=df.index)

    # Casos (escala log): semana atual e 7 anteriores
    for lag in range(N_LAGS):
        X[f"log_casos_lag{lag}"] = y.shift(lag)

    # Tendência
    X["cresc_1s"] = y - y.shift(1)
    X["cresc_4s"] = y - y.shift(4)
    X["media_4s"] = y.rolling(4).mean()

    # Clima (médias móveis suavizam o ruído semanal)
    X["tempmed_m2"] = df["tempmed"].rolling(2).mean()
    X["tempmed_m4"] = df["tempmed"].rolling(4).mean()
    X["umidmed_m4"] = df["umidmed"].rolling(4).mean()

    # Sinal do InfoDengue de crescimento
    X["p_rt1"] = df["p_rt1"]

    # Sazonalidade (posição no ano)
    ang = 2 * np.pi * df.index.day_of_year / 365.25
    X["sazon_sin"] = np.sin(ang)
    X["sazon_cos"] = np.cos(ang)

    # Alvos
    targets = pd.DataFrame({f"y_h{h}": y.shift(-h) for h in HORIZONS})

    out = pd.concat([X, targets], axis=1)
    out["meta_casos_est"] = df["casos_est"]
    return out


def main() -> None:
    df_raw = pd.read_parquet("data/raw/infodengue_rio.parquet")
    fm = build(df_raw)

    out = Path("data/processed/feature_matrix.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    fm.to_parquet(out)

    feats = [c for c in fm.columns if not c.startswith(("y_h", "meta_"))]
    complete = fm.dropna(subset=feats + ["y_h1"])
    print(f"Salvo em {out}")
    print(f"Linhas totais: {len(fm)} | Features: {len(feats)}")
    print(f"Linhas completas para treino (h=1): {len(complete)}")
    print(f"Última semana com features: {fm[feats].dropna().index.max().date()}")
    print(f"\nFeatures: {feats}")
    print(f"\nNaN por coluna (top 5):\n{fm.isna().sum().sort_values(ascending=False).head(5).to_string()}")


if __name__ == "__main__":
    main()