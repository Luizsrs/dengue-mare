from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

URL = "https://info.dengue.mat.br/api/alertcity"
RIO_GEOCODE = 3304557

def fetch_year(geocode: int, disease: str, year:int, retries: int = 3) -> list[dict]:
    params = {
        "geocode": geocode,
        "disease": disease,
        "format": "json",
        "ew_start": 53,
        "ey_start": year,
        "ey_end": year,
    }
    for attempt in range(1, retries +1 ):
        try:
            r = requests.get(URL, params=params, timeout=60)
            r.raise_for_status()
            return r.jason()
        except requests.RequestException as exc:
            logger.warning("Ano %d, tentativa %d/%d falhou: %s", year, attempt, retries, exc)
            time.sleep(5)
    logger.error("Ano %d: falha definitiva.", year)
    return []

def fetch_dengue(geocode: int = RIO_GEOCODE, disease: str = "dengue",
                start_year: int = 2019, end_year: int | None = None) -> pd.DataFrame:
    end_year = end_year or datetime.now().year
    records: list[dict] = []
    for year in range(start_year, end_year + 1):
        rows = fetch_year(geocode, disease, year)
        logger.info("%d: %d semanas", year, len(rows))
        records.extend
    
    if not records:
        raise RuntimeError("Nenhum dado retornado pelo InfoDengue.")

    df = pd.DataFrame(records)

    if pd.api.types.is_numeric_dtype(df["data_iniSE"]):
        df["data_iniSE"] = pd.to_datetime(df["data_iniSE"], unit="ms")
    else:
        df["data_iniSE"] = pd.to_datetime(df["data_iniSE"])

    df = (df.drop_duplicates(subset=["data_iniSE"])
            .sort_values("data_iniSE")
            .reset_index(drop=True))
    return df

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--geocode", type=int, default=RIO_GEOCODE)
    p.add_argument("--start-year", type=int, default=2019)
    p.add_argument("--output", default="data/raw/infodengue_rio.parquet")
    args = p.parse_args()

    df = fetch_dengue(geocode=args.geocode, start_year=args.start_year)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    print(f"\nSalvo em {out}  ({len(df)} semanas)")
    print(f"Período: {df['data_iniSE'].min().date()} -> {df['data_iniSE'].max().date()}")
    print(f"\nColunas disponíveis:\n{list(df.columns)}")
    cols = [c for c in ["data_iniSE", "SE", "casos", "casos_est", "p_rt1", "nivel"] if c in df.columns]
    print(f"\nÚltimas 8 semanas:\n{df[cols].tail(8).to_string(index=False)}")


if __name__ == "__main__":
    main()
          