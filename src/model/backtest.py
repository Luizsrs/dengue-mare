from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

HORIZONS = [1, 2, 4, 8]
TEST_START = "2022-01-01"
STEP = 4                      # reajusta o modelo a cada 4 semanas
ALTA = np.log(1.20)           # "alta" = aumento >= 20% vs semana atual
PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=4,
    min_child_samples=15, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1,
)


def feature_cols(fm: pd.DataFrame) -> list[str]:
    return [c for c in fm.columns if not c.startswith(("y_h", "meta_"))]


def run(fm: pd.DataFrame) -> pd.DataFrame:
    feats = feature_cols(fm)
    start = fm.index.searchsorted(pd.Timestamp(TEST_START))
    rows, models = [], {}

    for i in range(start, len(fm)):
        if (i - start) % STEP == 0:
            models = {}
            for h in HORIZONS:
                # só usa linhas cujo alvo (t+h) já era conhecido na origem i
                tr = fm.iloc[: i - h + 1].dropna(subset=feats + [f"y_h{h}"])
                y = tr[f"y_h{h}"]
                models[h] = (
                    LGBMRegressor(**PARAMS).fit(tr[feats], y),
                    LGBMRegressor(**PARAMS).fit(tr[feats], y - tr["log_casos_lag0"]),
                )

        x = fm.iloc[[i]][feats]
        if x.isna().any(axis=1).iloc[0]:
            continue
        base = float(x["log_casos_lag0"].iloc[0])

        for h in HORIZONS:
            y_true = fm.iloc[i][f"y_h{h}"]
            if np.isnan(y_true):
                continue
            m_nivel, m_delta = models[h]
            rows.append(dict(
                date=fm.index[i], h=h, base=base, y_true=float(y_true),
                lgbm_nivel=float(m_nivel.predict(x)[0]),
                lgbm_delta=base + float(m_delta.predict(x)[0]),
                naive=base,
                media4=float(x["media_4s"].iloc[0]),
            ))
    return pd.DataFrame(rows)


def main() -> None:
    fm = pd.read_parquet("data/processed/feature_matrix.parquet")
    res = run(fm)
    out = Path("data/processed/backtest.parquet")
    res.to_parquet(out, index=False)

    modelos = ["naive", "media4", "lgbm_nivel", "lgbm_delta"]
    for m in modelos:
        res[f"ae_{m}"] = (res["y_true"] - res[m]).abs()
        res[f"aec_{m}"] = (np.expm1(res["y_true"]) - np.expm1(res[m])).abs()

    print(f"Previsões avaliadas: {res['date'].nunique()} semanas "
          f"({res['date'].min().date()} -> {res['date'].max().date()})")

    print("\nErro médio em escala log (menor = melhor; 0.2 ~ erro de ~20%)")
    print(res.groupby("h")[[f"ae_{m}" for m in modelos]].mean().round(3).to_string())

    print("\nErro médio em casos/semana")
    print(res.groupby("h")[[f"aec_{m}" for m in modelos]].mean().round(0).to_string())

    print("\nAcerto de direção (alta >= 20%)")
    d = []
    for h, g in res.groupby("h"):
        real = (g["y_true"] - g["base"]) >= ALTA
        linha = {"h": h, "% semanas com alta real": round(real.mean() * 100, 1)}
        for m in ["lgbm_nivel", "lgbm_delta"]:
            prev = (g[m] - g["base"]) >= ALTA
            linha[f"acerto_{m}_%"] = round((prev == real).mean() * 100, 1)
        d.append(linha)
    print(pd.DataFrame(d).to_string(index=False))

    print("\nErro log por ano, h=4")
    g4 = res[res["h"] == 4].copy()
    g4["ano"] = g4["date"].dt.year
    print(g4.groupby("ano")[[f"ae_{m}" for m in modelos]].mean().round(3).to_string())


if __name__ == "__main__":
    main()