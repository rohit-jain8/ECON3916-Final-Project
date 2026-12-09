import streamlit as st
import pandas as pd
import altair as alt

st.title("Predicting Home Sale Prices in Ames, Iowa")
st.caption("Historical residential sales, 2006–2010")

metrics = pd.read_csv("model_metrics.csv").set_index("Model")

st.subheader("Model Performance Comparison")

chart_data = metrics[["CV MAE mean", "Test MAE"]].reset_index()
chart_data = chart_data.melt(
    id_vars="Model",
    var_name="Metric",
    value_name="MAE"
)

chart = alt.Chart(chart_data).mark_bar().encode(
    x=alt.X("Model:N", axis=alt.Axis(labelAngle=0)),
    xOffset="Metric:N",
    y=alt.Y("MAE:Q", title="Mean Absolute Error (USD)"),
    color="Metric:N",
    tooltip=["Model", "Metric", "MAE"]
).properties(height=350)

st.altair_chart(chart, use_container_width=True)

st.subheader("Model Evaluation Results")
st.dataframe(metrics.round(2))

st.caption("Lower MAE is better. These are historical estimates, not current market valuations.")
