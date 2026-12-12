import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer repeat-purchase scores", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("customer_repeat_scores.csv", index_col="Customer ID")


scores = load_data()

st.title("Customer repeat-purchase scores")
st.caption(
    "Probability that each customer buys again in the next ~90 days "
    "(LightGBM model on the UCI Online Retail II dataset)."
)

with st.expander("How to read this"):
    st.write(
        "Probabilities come from a LightGBM model trained on customer behaviour "
        "before 10 Sep 2011 and what customers did in the following 90 days. "
        "Use them to rank customers, not as exact percentages. "
        "Segments are RFM-based (recency and frequency). "
        "Tip: retention offers pay off most for valuable customers with a middling "
        "probability, for example the At risk and Can't lose segments at 20-60%."
    )

# sidebar filters
segments = sorted(scores["segment"].unique())
chosen = st.sidebar.multiselect("Segment", segments, default=segments)
low, high = st.sidebar.slider("Repeat probability range", 0.0, 1.0, (0.0, 1.0), 0.01)
min_spend = st.sidebar.number_input("Minimum total spend (£)", min_value=0, value=0, step=500)

filtered = scores[
    scores["segment"].isin(chosen)
    & scores["repeat_probability"].between(low, high)
    & (scores["monetary"] >= min_spend)
]

if filtered.empty:
    st.warning("No customers match these filters.")
    st.stop()

# headline numbers
c1, c2, c3 = st.columns(3)
c1.metric("Customers shown", f"{len(filtered):,}")
c2.metric("Average repeat probability", f"{filtered['repeat_probability'].mean():.0%}")
c3.metric("Total past spend", f"£{filtered['monetary'].sum():,.0f}")

# chart (percent, axis fixed from 0 to 100)
st.subheader("Average repeat probability by segment (%)")
chart_df = (
    filtered.groupby("segment")["repeat_probability"].mean().mul(100)
    .rename("avg_probability").reset_index()
)
chart = alt.Chart(chart_df).mark_bar().encode(
    x=alt.X("segment:N", sort="-y", title=None),
    y=alt.Y("avg_probability:Q", title="Average repeat probability (%)",
            scale=alt.Scale(domain=[0, 100])),
    tooltip=["segment", alt.Tooltip("avg_probability:Q", format=".0f", title="Average %")],
)
st.altair_chart(chart)

# table
st.subheader("Customers")
show = filtered.sort_values("repeat_probability", ascending=False)[
    ["segment", "repeat_probability", "recency", "frequency", "monetary", "orders_last_90d"]
]
st.dataframe(show.style.format({"repeat_probability": "{:.0%}", "monetary": "£{:,.0f}"}))

st.download_button(
    "Download this list as CSV",
    show.to_csv().encode("utf-8"),
    "filtered_customers.csv",
    "text/csv",
)
