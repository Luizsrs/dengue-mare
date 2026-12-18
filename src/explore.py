from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

df = pd.read_parquet("data/raw/infodengue_rio.parquet")
df["ano"] = df["SE"] // 100
df["semana"] = df["SE"] % 100

# --- Estatísticas gerais (alvo: casos_est) ---
s = df["casos_est"]
print("Casos estimados por semana (2019-2026)")
print(f"  mediana (P50): {s.quantile(0.50):.0f}")
print(f"  P75:           {s.quantile(0.75):.0f}")
print(f"  P90:           {s.quantile(0.90):.0f}")
print(f"  máximo:        {s.max():.0f}  (semana {df.loc[s.idxmax(), 'SE']})")

print("\nTotal de casos estimados por ano:")
print(df.groupby("ano")["casos_est"].sum().round(0).astype(int).to_string())

# --- Gráfico: uma linha por ano, eixo x = semana epidemiológica ---
fig = go.Figure()
for ano, g in df.groupby("ano"):
    fig.add_trace(go.Scatter(
        x=g["semana"], y=g["casos_est"], mode="lines", name=str(ano),
        line=dict(width=4 if ano == df["ano"].max() else 1.5),
    ))
fig.update_layout(
    title="Casos estimados de dengue por semana epidemiológica — Rio de Janeiro",
    xaxis_title="Semana epidemiológica", yaxis_title="Casos estimados",
    hovermode="x unified", height=500,
)
out = Path("data/raw/explore_casos.html")
fig.write_html(out)
print(f"\nGráfico salvo em {out}")