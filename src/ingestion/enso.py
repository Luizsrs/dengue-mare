import io
from pathlib import Path

import pandas as pd
import requests

URL = "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt"
HEADERS = {"User-Agent": "dengue-mare/0.1 (projeto academico)"}

# Mês central de cada trimestre móvel (DJF = dez-jan-fev -> janeiro)
CENTER = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
          "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


def fetch_roni() -> pd.DataFrame:
    r = requests.get(URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), sep=r"\s+")
    df.columns = ["seas", "yr", "roni"]
    df["month"] = df["seas"].map(CENTER)
    df["date"] = pd.to_datetime(
        pd.DataFrame({"year": df["yr"], "month": df["month"], "day": 1})
    )
    return df[["date", "seas", "roni"]].sort_values("date").reset_index(drop=True)


def main() -> None:
    df = fetch_roni()
    out = Path("data/raw/roni.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"Salvo em {out} ({len(df)} trimestres, até {df['seas'].iloc[-1]} {df['date'].iloc[-1].year})")
    print("\nÚltimos 6 trimestres:")
    print(df.tail(6).to_string(index=False))

    # RONI do trimestre NDJ (pico típico) vs. total de casos no ano seguinte
    dengue = pd.read_parquet("data/raw/infodengue_rio.parquet")
    dengue["ano"] = dengue["SE"] // 100
    total = dengue.groupby("ano")["casos_est"].sum().round(0).astype(int)

    ndj = df[df["seas"] == "NDJ"].copy()
    ndj["ano_seguinte"] = ndj["date"].dt.year + 1
    ndj = ndj.set_index("ano_seguinte")["roni"].rename("RONI_NDJ_ano_anterior")

    tab = pd.concat([ndj, total.rename("casos_est_ano")], axis=1).dropna().loc[2019:]
    print("\nEl Niño (NDJ do ano anterior) vs casos de dengue no ano:")
    print(tab.to_string())


if __name__ == "__main__":
    main()