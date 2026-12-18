import pandas as pd

raw = pd.read_parquet("data/raw/infodengue_rio.parquet")
raw[["data_iniSE", "SE", "casos", "casos_est"]].to_parquet(
    "data/processed/historico.parquet", index=False)
pd.read_parquet("data/raw/roni.parquet").to_parquet(
    "data/processed/roni.parquet", index=False)
print("historico.parquet e roni.parquet salvos em data/processed/")