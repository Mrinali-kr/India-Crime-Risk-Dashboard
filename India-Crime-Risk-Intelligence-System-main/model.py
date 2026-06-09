import streamlit as st
import pandas as pd
import plotly.express as px

st.title("India Crime Risk Dashboard")

# LOAD DATA
df = pd.read_csv("data/crime_dataset_final.csv")

st.write("Dataset Preview")
st.dataframe(df.head())

# State filter
state = st.selectbox("Select State", df["State"].unique())

filtered_df = df[df["State"] == state]

trend_df = filtered_df.melt(
    id_vars=["District"],
    value_vars=["Total_2020","Total_2021","Total_2022","Total_2023"],
    var_name="Year",
    value_name="Crimes"
)

fig = px.line(
    trend_df,
    x="Year",
    y="Crimes",
    color="District",
    title="Crime Trend"
)

st.plotly_chart(fig)