import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression

from src.model.backtest import PARAMS as REG_PARAMS
from src.model.backtest_prob import ALTA, HORIZONS, feature_cols
from src.model.backtest_prob import PARAMS as CLF_PARAMS

QUANTS = [0.1, 0.5, 0.9]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p)).reshape(-1, 1)


def main() -> None:
    fm = pd.read_parquet("data/processed/feature_matrix.parquet")
    bt = pd.read_parquet("data/processed/backtest_prob.parquet")
    feats = feature_cols(fm)

    x_now = fm[feats].dropna().iloc[[-1]]
    date_now = x_now.index[0]
    base = float(x_now["log_casos_lag0"].iloc[0])
    casos_now = float(np.expm1(base))

    rows = []
    for h in HORIZONS:
        tr = fm.dropna(subset=feats + [f"y_h{h}"])
        delta = tr[f"y_h{h}"] - tr["log_casos_lag0"]

        # Probabilidade de alta + calibração (Platt) com previsões fora da amostra
        clf = LGBMClassifier(**CLF_PARAMS).fit(tr[feats], (delta >= ALTA).astype(int))
        p_raw = float(clf.predict_proba(x_now)[0, 1])
        g = bt[bt["h"] == h]
        cal = LogisticRegression().fit(logit(g["p"].values), g["real"].values)
        p_cal = float(cal.predict_proba(logit(np.array([p_raw])))[0, 1])

        # Mediana e intervalo 10-90% da variação (regressão quantílica)
        qs = []
        for q in QUANTS:
            m = LGBMRegressor(**{**REG_PARAMS, "objective": "quantile", "alpha": q})
            m.fit(tr[feats], delta)
            qs.append(base + float(m.predict(x_now)[0]))
        qs = np.sort(qs)

        rows.append(dict(
            horizon=h,
            semana_alvo=(date_now + pd.Timedelta(weeks=h)).date().isoformat(),
            p_alta_bruta=round(p_raw, 2),
            p_alta=round(p_cal, 2),
            casos_p10=int(round(np.expm1(qs[0]))),
            casos_mediana=int(round(np.expm1(qs[1]))),
            casos_p90=int(round(np.expm1(qs[2]))),
        ))

    out = pd.DataFrame(rows)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out.to_parquet("data/processed/forecasts.parquet", index=False)

    payload = dict(
        semana_inicio=date_now.date().isoformat(),
        gerado_em=pd.Timestamp.today().strftime("%d/%m/%Y"),
        casos_estimados_semana_atual=int(round(casos_now)),
        previsoes=rows,
    )
    Path("data/processed/latest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Semana de referência: {date_now.date()}  |  casos estimados: {casos_now:.0f}")
    print("\n'p_alta' = chance de os casos estarem >=20% acima do atual na semana-alvo")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()