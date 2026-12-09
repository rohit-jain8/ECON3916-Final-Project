import streamlit as st
import pandas as pd

st.title("Predicting Home Sale Prices in Ames, Iowa")
st.caption("Historical residential sales, 2006–2010")

metrics = pd.read_csv("model_metrics.csv").set_index("Model")

st.subheader("Model Performance Comparison")

st.bar_chart(
    metrics[["CV MAE mean", "Test MAE"]],
    stack=False,
    x_label="Model",
    y_label="Mean Absolute Error (USD)"
)

st.subheader("Model Evaluation Results")
st.dataframe(metrics.round(2))

st.caption("Lower MAE is better. These are historical estimates, not current market valuations.")
