import streamlit as st
import pandas as pd
import altair as alt
import joblib
import json

st.set_page_config(
    page_title="Ames Housing Price Prediction",
    layout="wide"
)

st.title("Predicting Home Sale Prices in Ames, Iowa")
st.caption("Historical residential sales, 2006–2010")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


model = load_model()

with open("app_numbers.json") as f:
    numbers = json.load(f)

metrics = pd.read_csv("model_metrics.csv").set_index("Model")

st.header("Interactive Home Price Predictor")

st.write(
    "Adjust the property characteristics below to estimate "
    "a home's historical sale price using the random forest model."
)

neighborhoods = (
    model.named_steps["prep"]
    .named_transformers_["neighborhood"]
    .named_steps["encode"]
    .categories_[0]
    .tolist()
)

col1, col2 = st.columns(2)

with col1:
    gr_liv_area = st.slider(
        "Above-ground living area (sq. ft.)",
        500, 4000, 1500, step=50
    )

    overall_qual = st.slider(
        "Overall quality (1–10)",
        1, 10, 6
    )

    year_built = st.slider(
        "Year built",
        1872, 2010, 1990
    )

with col2:
    neighborhood = st.selectbox(
        "Neighborhood",
        neighborhoods
    )

    full_bath = st.slider(
        "Full bathrooms",
        0, 4, 2
    )

    bedroom_abvgr = st.slider(
        "Above-ground bedrooms",
        0, 6, 3
    )

property_data = pd.DataFrame([{
    "gr_liv_area": gr_liv_area,
    "overall_qual": overall_qual,
    "year_built": year_built,
    "neighborhood": neighborhood,
    "full_bath": full_bath,
    "bedroom_abvgr": bedroom_abvgr
}])[numbers["columns"]]

prediction = float(model.predict(property_data)[0])

lower = max(0, prediction + numbers["err_lo"])
upper = prediction + numbers["err_hi"]

col1, col2 = st.columns(2)

col1.metric(
    "Predicted Sale Price",
    f"${prediction:,.0f}"
)

col2.metric(
    "Estimated 90% Prediction Range",
    f"${lower:,.0f} – ${upper:,.0f}"
)

range_data = pd.DataFrame({
    "Estimate": ["Sale price"],
    "Lower": [lower],
    "Upper": [upper],
    "Prediction": [prediction]
})

range_line = alt.Chart(range_data).mark_rule(
    strokeWidth=6,
    color="#60A5FA"
).encode(
    x=alt.X("Lower:Q", title="Sale Price (USD)"),
    x2="Upper:Q",
    y=alt.Y("Estimate:N", title=None)
)

range_point = alt.Chart(range_data).mark_point(
    filled=True,
    size=180
).encode(
    x="Prediction:Q",
    y="Estimate:N",
    tooltip=["Prediction", "Lower", "Upper"]
)

st.altair_chart(
    (range_line + range_point).properties(height=100),
    use_container_width=True
)

st.caption(
    f"The empirical prediction range achieved "
    f"{numbers['measured_coverage']:.1%} coverage on "
    "held-out evaluation observations. This is an approximate "
    "range, not a guaranteed interval for every property."
)

st.divider()

st.header("Model Performance Comparison")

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

st.subheader("Test MAE with 95% Bootstrap Intervals")

interval_data = metrics.reset_index()

interval_lines = alt.Chart(interval_data).mark_rule(
    strokeWidth=3,
    color="#60A5FA"
).encode(
    x=alt.X("Model:N", axis=alt.Axis(labelAngle=0)),
    y=alt.Y("95% MAE lower:Q", title="Test MAE (USD)"),
    y2="95% MAE upper:Q"
)

interval_points = alt.Chart(interval_data).mark_point(
    filled=True,
    size=120
).encode(
    x="Model:N",
    y="Test MAE:Q",
    tooltip=[
        "Model",
        "Test MAE",
        "95% MAE lower",
        "95% MAE upper"
    ]
)

st.altair_chart(
    (interval_lines + interval_points).properties(height=300),
    use_container_width=True
)

rf = metrics.loc["Random forest"]
baseline = metrics.loc["Median benchmark"]

improvement = (
    1 - rf["Test MAE"] / baseline["Test MAE"]
) * 100

st.write(
    f"The random forest achieved a test MAE of "
    f"\\${rf['Test MAE']:,.0f}, with a 95% bootstrap interval "
    f"of \\${rf['95% MAE lower']:,.0f} to "
    f"\\${rf['95% MAE upper']:,.0f}. This represents "
    f"a {improvement:.1f}% reduction in MAE relative "
    "to the median benchmark."
)

st.caption(
    "The bootstrap interval describes uncertainty in estimated "
    "model performance, rather than uncertainty in an individual "
    "home price. More representative evaluation data could "
    "improve the precision of this estimate."
)

st.subheader("Model Evaluation Results")
st.dataframe(metrics.round(2), use_container_width=True)

st.divider()

st.header("Recommendation and Limitations")

st.write(
    "Real estate professionals should use the random forest "
    "model as an initial property valuation and screening tool, "
    "rather than as a substitute for a professional appraisal."
)

st.write(
    "Above-ground living area is the strongest predictor of "
    "sale price. This is predictive importance, not a causal "
    "effect. Establishing causality would require a credible "
    "research design that accounts for confounding factors."
)

st.warning(
    "The model was trained on historical Ames housing data. "
    "It should not be relied upon for current market valuations "
    "or substantially different housing markets without updated "
    "data and further validation."
)
