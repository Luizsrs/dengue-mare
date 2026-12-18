import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

HORIZONS = [1, 2, 4, 8]
TEST_START = "2022-01-01"
STEP = 4
ALTA = np.log(1.20)
PARAMS = dict(
    n_estimators=200, learning_rate=0.03, num_leaves=6, max_depth=3,
    min_child_samples=20, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=2.0, random_state=42, verbose=-1,
)


def feature_cols(fm):
    return [c for c in fm.columns if not c.startswith(("y_h", "meta_"))]


def proba(model, x) -> float:
    if len(model.classes_) < 2:
        return float(model.classes_[0] == 1)
    return float(model.predict_proba(x)[0, 1])


def run(fm: pd.DataFrame) -> pd.DataFrame:
    feats = feature_cols(fm)
    start = fm.index.searchsorted(pd.Timestamp(TEST_START))
    rows, models = [], {}

    for i in range(start, len(fm)):
        if (i - start) % STEP == 0:
            models = {}
            for h in HORIZONS:
                tr = fm.iloc[: i - h + 1].dropna(subset=feats + [f"y_h{h}"])
                lab = ((tr[f"y_h{h}"] - tr["log_casos_lag0"]) >= ALTA).astype(int)
                models[h] = LGBMClassifier(**PARAMS).fit(tr[feats], lab)

        x = fm.iloc[[i]][feats]
        if x.isna().any(axis=1).iloc[0]:
            continue
        base = float(x["log_casos_lag0"].iloc[0])
        for h in HORIZONS:
            y_true = fm.iloc[i][f"y_h{h}"]
            if np.isnan(y_true):
                continue
            rows.append(dict(
                date=fm.index[i], h=h,
                real=int((y_true - base) >= ALTA),
                p=proba(models[h], x),
                trend=float(x["cresc_4s"].iloc[0]),   # regra simples de tendência
            ))
    return pd.DataFrame(rows)


def main() -> None:
    fm = pd.read_parquet("data/processed/feature_matrix.parquet")
    res = run(fm)
    res.to_parquet("data/processed/backtest_prob.parquet", index=False)

    print("Probabilidade de alta (>=20%): modelo vs. regras simples")
    print("AUC: 0,5 = acaso, 1,0 = perfeito | Brier: menor = melhor\n")
    linhas = []
    for h, g in res.groupby("h"):
        base = g["real"].mean()
        linhas.append({
            "h": h,
            "%alta_real": round(base * 100, 1),
            "AUC_modelo": round(roc_auc_score(g["real"], g["p"]), 3),
            "AUC_tendencia4s": round(roc_auc_score(g["real"], g["trend"]), 3),
            "Brier_modelo": round(brier_score_loss(g["real"], g["p"]), 3),
            "Brier_so_taxa_base": round(base * (1 - base), 3),
        })
    print(pd.DataFrame(linhas).to_string(index=False))

    for h in [2, 4]:
        g = res[res["h"] == h].copy()
        g["faixa"] = pd.cut(g["p"], [0, .1, .25, .5, .75, 1.0], include_lowest=True)
        cal = g.groupby("faixa", observed=True).agg(
            n=("real", "size"), prob_prevista=("p", "mean"), freq_observada=("real", "mean"))
        print(f"\nCalibração h={h} (a prob. prevista bate com o que aconteceu?)")
        print(cal.round(2).to_string())


if __name__ == "__main__":
    main()