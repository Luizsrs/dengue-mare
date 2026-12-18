# Monitoramento de dengue — Rio de Janeiro

Painel de monitoramento semanal de casos de dengue com probabilidade de aumento
nas próximas semanas e contexto do El Niño.

**Aviso:** protótipo para fins de pesquisa. Não substitui os boletins e alertas
oficiais da vigilância em saúde.

## Como funciona
1. **Casos:** InfoDengue (casos estimados, com correção de atraso de notificação)
2. **El Niño:** índice RONI da NOAA/CPC (apenas como contexto, não entra no alerta)
3. **Modelo:** LightGBM, treinado em escala logarítmica, com validação walk-forward
4. **Saída:** nível atual (comparado a 2019–2026) + chance de aumento ≥ 20% em 4 semanas
5. **Atualização:** automática toda segunda-feira (GitHub Actions)

## Limitações
- Escala: município do Rio de Janeiro (não o Complexo da Maré especificamente)
- Série curta (2019–2026) com uma epidemia excepcional em 2024
- A validação usa dados já revisados; no uso real, o desempenho tende a ser menor

## Rodar localmente
​```
pip install -r requirements.txt
python -m src.ingestion.infodengue
python -m src.ingestion.enso
python -m src.features.builder
python -m src.model.backtest_prob
python -m src.model.forecast
python -m src.export_painel
streamlit run dashboard/app.py
​```