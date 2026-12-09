import streamlit as st
import pandas as pd
st.title("Predicting Home Sale Prices in Ames, Iowa")
st.caption("Historical residential sales, 2006–2010")
metrics = pd.read_csv("model_metrics.csv").set_index("Model")
st.bar_chart(metrics[["CV MAE mean", "Test MAE"]])
st.dataframe(metrics.round(2))
st.caption("Lower MAE is better. These are historical estimates, not current market valuations.")
