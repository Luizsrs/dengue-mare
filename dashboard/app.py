import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Dengue — monitoramento", page_icon="🦟", layout="wide")


@st.cache_data(ttl=3600)
def load():
    hist = pd.read_parquet("data/processed/historico.parquet")
    fc = pd.read_parquet("data/processed/forecasts.parquet")
    roni = pd.read_parquet("data/processed/roni.parquet")
    meta = json.loads(Path("data/processed/latest.json").read_text(encoding="utf-8"))
    return hist, fc, roni, meta


hist, fc, roni, meta = load()
hist["ano"] = hist["SE"] // 100
hist["semana"] = hist["SE"] % 100

atual = meta["casos_estimados_semana_atual"]
p75, p90 = hist["casos_est"].quantile([0.75, 0.90])

# --- Nível atual (comparado à série 2019-2026; limiares provisórios) ---
if atual < p75:
    nivel, cor, icone = "Baixo a moderado", "#2D8653", "🟢"
elif atual < p90:
    nivel, cor, icone = "Elevado", "#C17E1A", "🟡"
else:
    nivel, cor, icone = "Muito elevado", "#B83232", "🔴"

# --- Tendência (probabilidade calibrada de alta >=20% em 4 semanas) ---
p4 = float(fc.loc[fc["horizon"] == 4, "p_alta"].iloc[0])
if p4 < 0.25:
    tend, tcor, tend_txt = "Alta pouco provável", "#2D8653", "pouco provável"
elif p4 < 0.5:
    tend, tcor, tend_txt = "Alta possível", "#C17E1A", "possível"
else:
    tend, tcor, tend_txt = "Alta provável", "#B83232", "provável"

st.title("🦟 Monitoramento de dengue — Rio de Janeiro")
se_ult = int(hist.sort_values("data_iniSE")["SE"].iloc[-1])
data_ult = pd.to_datetime(meta["semana_inicio"]).strftime("%d/%m/%Y")
st.caption(f"Última semana disponível: SE {se_ult % 100}/{se_ult // 100} "
           f"(iniciada em {data_ult}) · Fonte: InfoDengue (casos estimados) · "
           "Contexto: NOAA (El Niño)")

atual_fmt = f"{atual:,}".replace(",", ".")
st.markdown(
    f"**Resumo:** o nível de casos está **{nivel.lower()}** "
    f"({atual_fmt} casos estimados na última semana) e um aumento nas próximas "
    f"4 semanas é **{tend_txt}**. O período de verão costuma trazer mais casos "
    "de dengue no Rio, então essa tendência é esperada para a época."
)

c1, c2, c3 = st.columns(3)
c1.markdown(f"<div style='border-left:5px solid {cor};padding:.5rem 1rem'>"
            f"<div style='color:#666'>Nível atual</div>"
            f"<div style='font-size:1.6rem;font-weight:600;color:{cor}'>{icone} {nivel}</div></div>",
            unsafe_allow_html=True)
c2.markdown(f"<div style='border-left:5px solid {tcor};padding:.5rem 1rem'>"
            f"<div style='color:#666'>Tendência (4 semanas)</div>"
            f"<div style='font-size:1.6rem;font-weight:600;color:{tcor}'>{tend}</div>"
            f"<div style='color:#666'>~{p4*100:.0f}% de chance de aumento ≥ 20% "
            f"em relação à semana atual</div></div>",
            unsafe_allow_html=True)
c3.metric(f"Casos estimados (SE {se_ult % 100})", atual_fmt)

st.markdown("---")

# --- Gráfico principal: últimas 52 semanas + previsão ---
st.subheader("Últimas semanas e previsão")
ult = hist.sort_values("data_iniSE").tail(52)
fcp = fc[fc["horizon"] <= 4]
datas = list(pd.to_datetime(fcp["semana_alvo"]))
med = fcp["casos_mediana"].tolist()
sobe = (fcp["casos_p90"] - fcp["casos_mediana"]).tolist()
desce = (fcp["casos_mediana"] - fcp["casos_p10"]).tolist()

fig = go.Figure()
fig.add_trace(go.Scatter(x=ult["data_iniSE"], y=ult["casos_est"], mode="lines",
                         name="Casos estimados", line=dict(color="#8a8f98", width=2)))
fig.add_trace(go.Scatter(
    x=[ult["data_iniSE"].iloc[-1]] + datas,
    y=[float(ult["casos_est"].iloc[-1])] + med,
    mode="markers+lines", name="Previsão (mediana)",
    line=dict(color="#D84040", dash="dot"),
    marker=dict(size=[0] + [9] * len(med)),
    error_y=dict(type="data", symmetric=False, array=[0] + sobe, arrayminus=[0] + desce),
))
fig.add_hline(y=p75, line_dash="dot", line_color="#C17E1A",
              annotation_text="limiar 'elevado'", annotation_position="top left")
fig.add_hline(y=p90, line_dash="dot", line_color="#B83232",
              annotation_text="limiar 'muito elevado'", annotation_position="top left")
fig.update_layout(height=380, hovermode="x unified", yaxis_title="Casos por semana",
                  margin=dict(l=40, r=20, t=20, b=40),
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")
st.caption("Barras = faixa de 10% a 90%. A previsão é mostrada só até 4 semanas: "
           "horizontes maiores ainda são pouco confiáveis. Faixa indicativa, "
           "ainda não validada.")

# --- Esta temporada vs. anos anteriores ---
st.subheader("Esta temporada comparada a outros anos")
anos = st.multiselect("Anos", [2022, 2023, 2024, 2025, 2026], default=[2023, 2025, 2026])
fig2 = go.Figure()
for ano in anos:
    g = hist[hist["ano"] == ano]
    fig2.add_trace(go.Scatter(x=g["semana"], y=g["casos_est"], mode="lines", name=str(ano),
                              line=dict(width=4 if ano == 2026 else 1.5)))
fig2.update_layout(height=350, xaxis_title="Semana epidemiológica",
                   yaxis_title="Casos estimados", hovermode="x unified",
                   legend=dict(orientation="h", y=1.1),
                   margin=dict(l=40, r=20, t=20, b=40))
st.plotly_chart(fig2, width="stretch")
st.caption("2024 foi uma epidemia excepcional: ative-o na lista acima para comparar.")

# --- Contexto El Niño ---
st.subheader("Contexto: El Niño (índice RONI)")
r = roni[roni["date"] >= roni["date"].max() - pd.DateOffset(months=36)]
fig3 = go.Figure(go.Scatter(x=r["date"], y=r["roni"], mode="lines+markers",
                            line=dict(color="#1f77b4")))
fig3.add_hline(y=0.5, line_dash="dash", line_color="gray",
               annotation_text="limiar de El Niño (+0,5)",
               annotation_position="bottom left")
fig3.update_layout(height=300, yaxis_title="RONI (°C)", margin=dict(l=40, r=20, t=20, b=40))
st.plotly_chart(fig3, width="stretch")
ultimo = roni.iloc[-1]
st.info(f"Último valor disponível: **{ultimo['roni']:.2f} °C** (trimestre {ultimo['seas']}). "
        "O El Niño é mostrado como contexto e **não entra no cálculo do alerta**: "
        "há poucos eventos fortes na série histórica para o modelo aprender essa relação.")

with st.expander("Como ler este painel e limitações"):
    st.markdown(
        f"- **Nível atual:** compara a semana com a série de 2019–2026 "
        f"(limiares provisórios: {p75:.0f} e {p90:.0f} casos/semana). "
        "A série tem uma epidemia muito grande (2024), o que distorce esses limiares.\n"
        "- **Tendência:** probabilidade estimada de os casos subirem ≥ 20% em 4 semanas. "
        "No teste histórico o modelo ordena bem as semanas, mas os números exatos são aproximados.\n"
        "- **Dados recentes são revisados:** as últimas semanas ainda são completadas pelo InfoDengue.\n"
        "- **Escala:** município do Rio de Janeiro, não o Complexo da Maré especificamente."
    )

st.markdown("---")
st.caption(
    f"Dados processados em {meta.get('gerado_em', '—')}. Protótipo de monitoramento "
    "para fins de pesquisa: **não substitui os boletins e alertas oficiais** da "
    "vigilância em saúde. Casos estimados: InfoDengue (Fiocruz/FGV). "
    "Índice de El Niño: NOAA/CPC."
)