import streamlit as st
import pandas as pd
import plotly.express as px
import json
import ollama
import cv2
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from PIL import Image

st.set_page_config(
    page_title="India Crime Risk Intelligence",
    layout="wide"
)

st.title("India Crime Risk Intelligence System")
st.caption("Machine Learning + Geospatial + GenAI Crime Analytics Dashboard")

# ----------------------------------------------------
# LOAD DATA
# ----------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("data/crime_dataset_final.csv")

@st.cache_data
def load_geojson():
    with open("data/india_states.geojson") as f:
        return json.load(f)

df = load_data().copy()

# Remove non-geographic police units
invalid_districts = [
    "Railways",
    "Crime Branch",
    "Cyber Cell",
    "Economic Offences Wing",
    "All Districts",
    "Commissionerate",
    "Irrigation & Power",
    "Narcotic",
    "Bureau of Investigation",
    "SSB",
    "Cyber",
    "STF",
    "CID",
]

df = df[~df["District"].str.contains("|".join(invalid_districts), case=False, na=False)]
geojson = load_geojson()

# ----------------------------------------------------
# GEN AI FUNCTION (FIXED CRASH)
# ----------------------------------------------------

def generate_ai_insight(prompt):

    try:
        response = ollama.chat(
            model="phi3:mini",
            messages=[
                {"role":"user","content":prompt}
            ],
            options={
                "temperature":0.1,
                "num_predict":120
            }
        )

        return response["message"]["content"]

    except Exception:
        return "AI summary is not available right now. Dataset-based answers are still working."

# ----------------------------------------------------
# WEIGHTED CRIME SCORE
# ----------------------------------------------------

df["Weighted_Crime"] = (
      df["Total_2020"] * 0.1
    + df["Total_2021"] * 0.2
    + df["Total_2022"] * 0.3
    + df["Total_2023"] * 0.4
)
# ----------------------------------------------------
# DERIVED METRICS
# ----------------------------------------------------

df["YoY_Growth_2023"] = (
    (df["Total_2023"] - df["Total_2022"]) /
    df["Total_2022"].replace(0, 1)
) * 100

df["Crime_Type_Balance"] = (
    df["IPC_2023"] / df["Total_2023"].replace(0, 1)
) * 100
# ----------------------------------------------------
# ML MODEL
# ----------------------------------------------------

@st.cache_resource
def train_model(_data):

    X = _data[["Total_2020","Total_2021","Total_2022"]]
    y = _data["Total_2023"]

    model = RandomForestRegressor(
        n_estimators=120,
        random_state=42
    )

    model.fit(X,y)

    return model

model = train_model(df)

# ----------------------------------------------------
# FORECAST 2024
# ----------------------------------------------------

f2024 = pd.DataFrame({
    "Total_2020":df["Total_2021"],
    "Total_2021":df["Total_2022"],
    "Total_2022":df["Total_2023"]
})

df["Predicted_2024"] = model.predict(f2024)

# ----------------------------------------------------
# FORECAST 2025
# ----------------------------------------------------

f2025 = pd.DataFrame({
    "Total_2020":df["Total_2022"],
    "Total_2021":df["Total_2023"],
    "Total_2022":df["Predicted_2024"]
})

df["Predicted_2025"] = model.predict(f2025)
df["Forecast_Change_2024"] = df["Predicted_2024"] - df["Total_2023"]
df["Forecast_Change_2025"] = df["Predicted_2025"] - df["Total_2023"]
df["Forecast_Change_2024_vs_2022"] = df["Predicted_2024"] - df["Total_2022"]
df["Forecast_Change_2025_vs_2022"] = df["Predicted_2025"] - df["Total_2022"]

def answer_from_data(question, df):
    q = question.lower().strip()

    if "highest crime state" in q or "which state has the highest crime" in q:
        state_totals = df.groupby("State")["Total_2023"].sum().sort_values(ascending=False)
        top_state = state_totals.index[0]
        top_value = int(state_totals.iloc[0])
        return f"The state with the highest total crimes in 2023 is {top_state} with {top_value} crimes."

    if "lowest crime state" in q or "which state has the lowest crime" in q:
        state_totals = df.groupby("State")["Total_2023"].sum().sort_values()
        low_state = state_totals.index[0]
        low_value = int(state_totals.iloc[0])
        return f"The state with the lowest total crimes in 2023 is {low_state} with {low_value} crimes."

    if "highest crime district" in q or "which district has the highest crime" in q:
        top_row = df.sort_values("Total_2023", ascending=False).iloc[0]
        return f"The district with the highest total crimes in 2023 is {top_row['District']}, {top_row['State']} with {int(top_row['Total_2023'])} crimes."

    if "highest risk district" in q:
        top_row = df.sort_values("Normalized_risk_score", ascending=False).iloc[0]
        return f"The highest risk district is {top_row['District']}, {top_row['State']} with a risk score of {round(top_row['Normalized_risk_score'], 3)}."

    if "top 5 states" in q:
        top5 = df.groupby("State")["Total_2023"].sum().sort_values(ascending=False).head(5)
        lines = [f"{i+1}. {state} - {int(value)} crimes" for i, (state, value) in enumerate(top5.items())]
        return "Top 5 states by total crimes in 2023:\n" + "\n".join(lines)

    if "top 5 districts" in q:
        top5 = df.sort_values("Total_2023", ascending=False).head(5)
        lines = [
            f"{i+1}. {row['District']}, {row['State']} - {int(row['Total_2023'])} crimes"
            for i, (_, row) in enumerate(top5.iterrows())
        ]
        return "Top 5 districts by total crimes in 2023:\n" + "\n".join(lines)

    if "total ipc crimes" in q:
        return f"Total IPC crimes in 2023 are {int(df['IPC_2023'].sum())}."

    if "total sll crimes" in q:
        return f"Total SLL crimes in 2023 are {int(df['SLL_2023'].sum())}."

    return None

# ----------------------------------------------------
# FORECAST 2026
# ----------------------------------------------------

f2026 = pd.DataFrame({
    "Total_2020": df["Total_2023"],
    "Total_2021": df["Predicted_2024"],
    "Total_2022": df["Predicted_2025"]
})

df["Predicted_2026"] = model.predict(f2026)

# ----------------------------------------------------
# FORECAST CHANGE VS 2022 BASELINE
# ----------------------------------------------------

df["Change_2023_vs_2022"] = df["Total_2023"] - df["Total_2022"]
df["Change_2024_vs_2022"] = df["Predicted_2024"] - df["Total_2022"]
df["Change_2025_vs_2022"] = df["Predicted_2025"] - df["Total_2022"]
df["Change_2026_vs_2022"] = df["Predicted_2026"] - df["Total_2022"]
# ----------------------------------------------------
# SIDEBAR
# ----------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "State Analysis",
        "District Search",
        "Crime Forecast Map",
        "Crime Intelligence Report",
        "AI Crime Chatbot",
        "Crowd Risk Detection",
        "Dataset Explorer"
    ]
)

# ====================================================
# OVERVIEW
# ====================================================
if page == "Overview":

    st.header("India Crime Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Districts", df["District"].nunique())
    col2.metric("Total Crimes (2023)", int(df["Total_2023"].sum()))
    col3.metric("Average Risk Score", round(df["Normalized_risk_score"].mean(), 3))

    total_2022 = int(df["Total_2022"].sum())
    total_2023 = int(df["Total_2023"].sum())
    national_growth = ((total_2023 - total_2022) / total_2022) * 100 if total_2022 != 0 else 0

    if national_growth > 10:
        st.error(f"National crime increased by {national_growth:.1f}% from 2022 to 2023.")
    elif national_growth > 3:
        st.warning(f"National crime increased moderately by {national_growth:.1f}% from 2022 to 2023.")
    elif national_growth < -5:
        st.success(f"National crime decreased by {abs(national_growth):.1f}% from 2022 to 2023.")
    else:
        st.info(f"National crime remained relatively stable with a {national_growth:.1f}% change from 2022 to 2023.")

    st.divider()
    st.subheader("Top 5 States by Total Crimes (2023)")

    top_states = (
        df.groupby("State")["Total_2023"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .reset_index()
    )

    fig_states = px.bar(
        top_states,
        x="State",
        y="Total_2023",
        color="State",
        title="Top 5 States by Total Crimes"
    )
    st.plotly_chart(fig_states, use_container_width=True)

    st.divider()
    st.subheader("Top 10 High Risk Districts")

    top_districts = (
        df.sort_values("Normalized_risk_score", ascending=False)
        .head(10)
        .copy()
    )

    fig_districts = px.bar(
        top_districts,
        x="District",
        y="Normalized_risk_score",
        color="State",
        title="Top 10 High Risk Districts"
    )
    st.plotly_chart(fig_districts, use_container_width=True)

    st.divider()

    if st.button("Generate National Crime Insight"):

        total = int(df["Total_2023"].sum())

        prompt = f"""
        Provide a short crime intelligence summary.

        Total crimes in India in 2023: {total}

        Identify patterns and key risk areas.
        """

        with st.spinner("Generating AI Insight..."):
            insight = generate_ai_insight(prompt)

        st.info(insight)

# ====================================================
# STATE ANALYSIS
# ====================================================

elif page == "State Analysis":

    st.header("State Crime Analysis")

    states = sorted(df["State"].unique())

    selected_state = st.selectbox("Select State",states)

    state_df = df[df["State"]==selected_state]

    c1,c2,c3 = st.columns(3)

    c1.metric("Districts",state_df["District"].nunique())
    c2.metric("Total Crimes 2023",int(state_df["Total_2023"].sum()))
    c3.metric("Avg Risk Score",round(state_df["Normalized_risk_score"].mean(),3))

    state_total_2022 = state_df["Total_2022"].sum()
    state_total_2023 = state_df["Total_2023"].sum()
    state_growth = ((state_total_2023 - state_total_2022) / state_total_2022) * 100 if state_total_2022 != 0 else 0

    st.caption(f"State-wide crime change from 2022 to 2023: {state_growth:.1f}%")

    if state_growth > 15:
        st.error("This state shows strong crime growth and may need focused intervention.")
    elif state_growth > 5:
        st.warning("This state shows moderate growth in crime levels.")
    elif state_growth < -10:
        st.success("This state shows improving crime conditions.")
    else:
        st.info("This state appears relatively stable year over year.")

    st.divider()

    top = state_df.sort_values(
        "Normalized_risk_score",
        ascending=False
    ).head(5)

    fig = px.bar(
        top,
        x="District",
        y="Normalized_risk_score",
        color="Risk_Category"
    )

    st.plotly_chart(fig,use_container_width=True)

# ====================================================
# DISTRICT SEARCH
# ====================================================

elif page == "District Search":

    st.header("District Crime Lookup")

    district = st.selectbox(
        "Search District",
        sorted(df["District"].unique())
    )

    district_df = df[df["District"]==district]

    state = district_df["State"].values[0]

    st.subheader(f"{district}, {state}")

    c1,c2,c3 = st.columns(3)

    c1.metric("Total Crimes 2023",int(district_df["Total_2023"].values[0]))
    c2.metric("Risk Score",round(district_df["Normalized_risk_score"].values[0],3))
    c3.metric("Risk Category",district_df["Risk_Category"].values[0])

    st.divider()

    st.subheader("Crime Trend")

    trend = pd.DataFrame({
    "Year":[2020,2021,2022,2023,2024,2025],
    "Crimes":[
        district_df["Total_2020"].values[0],
        district_df["Total_2021"].values[0],
        district_df["Total_2022"].values[0],
        district_df["Total_2023"].values[0],
        district_df["Predicted_2024"].values[0],
        district_df["Predicted_2025"].values[0]
    ],
    "Type":[
        "Actual","Actual","Actual","Actual","Predicted","Predicted"
    ]
    })

    fig = px.line(
    trend,
    x="Year",
    y="Crimes",
    color="Type",
    markers=True,
    line_dash="Type"
    )

    st.plotly_chart(fig,use_container_width=True)

    current = district_df["Total_2023"].values[0]
    pred_2025 = district_df["Predicted_2025"].values[0]
    future_growth = ((pred_2025 - current) / current) * 100 if current != 0 else 0

    st.caption(f"Projected change by 2025: {future_growth:.1f}%")

    if future_growth > 15:
        st.error("Projected crime increase in this district. Preventive action recommended.")
    elif future_growth > 5:
        st.warning("Moderate crime growth predicted. Monitoring advised.")
    elif future_growth < -10:
        st.success("Crime expected to decrease based on model forecast.")
    else:
        st.info("Crime levels predicted to remain relatively stable.")
# ====================================================
# CRIME FORECAST MAP (RED SHADES ONLY)
# ====================================================
elif page == "Crime Forecast Map":

    st.header("India Crime Forecast Map")

    map_mode = st.radio(
        "Select View",
        ["Crime Volume", "Change vs 2022 Baseline"],
        horizontal=True
    )

    if map_mode == "Crime Volume":
        year = st.slider("Select Year", 2020, 2026, 2023, key="crime_volume_slider")
    else:
        year = st.slider("Select Comparison Year", 2023, 2026, 2024, key="baseline_change_slider")

    if map_mode == "Crime Volume":

        if year <= 2023:
            col = f"Total_{year}"
            label = "Actual Data"
        else:
            col = f"Predicted_{year}"
            label = "ML Forecast"

        state_crime = df.groupby("State")[col].sum().reset_index()

        st.caption(f"{year} • {label}")

        fig = px.choropleth(
            state_crime,
            geojson=geojson,
            locations="State",
            featureidkey="properties.NAME_1",
            color=col,
            color_continuous_scale=[
                "#ffe5e5",
                "#ff9999",
                "#ff4d4d",
                "#cc0000",
                "#660000"
            ]
        )

    else:

        if year == 2023:
            col = "Change_2023_vs_2022"
        elif year == 2024:
            col = "Change_2024_vs_2022"
        elif year == 2025:
            col = "Change_2025_vs_2022"
        else:
            col = "Change_2026_vs_2022"

        state_crime = df.groupby("State")[col].sum().reset_index()

        st.caption(f"{year} • Change Compared to 2022 Baseline")

        fig = px.choropleth(
            state_crime,
            geojson=geojson,
            locations="State",
            featureidkey="properties.NAME_1",
            color=col,
            color_continuous_scale="RdYlGn_r"
        )

    fig.update_geos(
        fitbounds="locations",
        visible=False
    )

    st.plotly_chart(fig, use_container_width=True)

    if map_mode == "Change vs 2022 Baseline":
        st.info(
            " This view shows how crime levels are changing relative to the 2022 baseline, "
            "helping identify long-term escalation and de-escalation patterns across states."
        )
    if map_mode == "Change vs 2022 Baseline":
        top_states_change = state_crime.sort_values(col, ascending=False).head(5).copy()
        top_states_change[col] = top_states_change[col].round(2)

        st.subheader("Top 5 States with Highest Forecast Increase")
        st.dataframe(top_states_change, use_container_width=True, hide_index=True)
# ====================================================
# CRIME INTELLIGENCE REPORT (POLICE USE CASE)
# ====================================================
elif page == "Crime Intelligence Report":

    st.header("🚔 Crime Intelligence Report")
    st.caption("For Police & Crime Intelligence Agencies - Identify Success Strategies & Alert Zones")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("SUCCESS ZONES (Crime Decreasing)")
        success = df[df["YoY_Growth_2023"] < -15].sort_values("YoY_Growth_2023").head(8)

        if len(success) > 0:
            success_display = success[["District", "State", "Total_2022", "Total_2023", "YoY_Growth_2023"]].copy()
            success_display["YoY_Growth_2023"] = success_display["YoY_Growth_2023"].round(2).astype(str) + "%"
            success_display.columns = ["District", "State", "2022", "2023", "Change"]
            st.dataframe(success_display, use_container_width=True)
            st.success(f"💡 {len(success)} districts showing >15% crime reduction. Recommend replicating their strategies.")
        else:
            st.info("No districts with >15% crime reduction found.")

    with col_b:
        st.subheader("ALERT ZONES (Crime Increasing)")
        alert = df[df["YoY_Growth_2023"] > 15].sort_values("YoY_Growth_2023", ascending=False).head(8)

        if len(alert) > 0:
            alert_display = alert[["District", "State", "Total_2022", "Total_2023", "YoY_Growth_2023"]].copy()
            alert_display["YoY_Growth_2023"] = alert_display["YoY_Growth_2023"].round(2).astype(str) + "%"
            alert_display.columns = ["District", "State", "2022", "2023", "Change"]
            st.dataframe(alert_display, use_container_width=True)
            st.error(f"⚠️ {len(alert)} districts showing >15% crime increase. Require immediate resource allocation.")
        else:
            st.info("No districts with >15% crime increase found.")

    st.divider()

    st.subheader("📊 Crime Type Breakdown (2023)")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total IPC Crimes", int(df["IPC_2023"].sum()))
    with col2:
        st.metric("Total SLL Crimes", int(df["SLL_2023"].sum()))

    crime_by_state = df.groupby("State")[["IPC_2023", "SLL_2023"]].sum().reset_index()
    crime_by_state_sorted = crime_by_state.sort_values("IPC_2023", ascending=True).tail(10)

    crime_melted = crime_by_state_sorted.melt(
        id_vars="State",
        value_vars=["IPC_2023", "SLL_2023"],
        var_name="Crime_Type",
        value_name="Crime_Count"
    )

    fig = px.bar(
        crime_melted,
        x="Crime_Count",
        y="State",
        color="Crime_Type",
        orientation="h",
        title="Crime Type Distribution (Top 10 States)",
        barmode="stack",
        labels={
            "Crime_Count": "Crime Count",
            "Crime_Type": "Crime Type"
        }
    )

    fig.for_each_trace(
        lambda t: t.update(
            name="IPC Crimes" if t.name == "IPC_2023" else "SLL Crimes"
        )
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("🎯 Resource Allocation Recommendation")

    top_alert = alert.head(3) if len(alert) > 0 else pd.DataFrame()
    top_success = success.head(3) if len(success) > 0 else pd.DataFrame()

    if len(top_alert) > 0 and len(top_success) > 0:
        alert_crimes = top_alert["Total_2023"].sum()
        success_crimes = top_success["Total_2023"].sum()

        st.info(
            f"""
**Recommendation:** Reallocate {round((alert_crimes / (alert_crimes + success_crimes) * 100))}% of resources from 
{', '.join(top_success['District'].head(2).values)} (declining crime) to 
{', '.join(top_alert['District'].head(2).values)} (increasing crime).
"""
        )

    df["Priority_Score"] = (
        df["YoY_Growth_2023"].fillna(0) * 0.6 +
        df["Normalized_risk_score"].fillna(0) * 100 * 0.4
    )

    st.subheader("Priority Watchlist")

    watchlist = df.sort_values(
        "Priority_Score",
        ascending=False
    ).head(10)[["District", "State", "Total_2023", "YoY_Growth_2023", "Normalized_risk_score", "Priority_Score"]].copy()

    watchlist["YoY_Growth_2023"] = watchlist["YoY_Growth_2023"].round(2)
    watchlist["Normalized_risk_score"] = watchlist["Normalized_risk_score"].round(3)
    watchlist["Priority_Score"] = watchlist["Priority_Score"].round(2)

    st.dataframe(watchlist, use_container_width=True, hide_index=True)
# ====================================================
# AI CHATBOT
# ====================================================

elif page == "AI Crime Chatbot":

    st.header("Crime Intelligence Chatbot")
    st.caption("Powered by Local Data Context - Ask questions about India's crime patterns")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    user_input = st.chat_input("Ask about crime patterns, districts, trends...")

    if user_input:

        st.session_state.messages.append(
            {"role":"user","content":user_input}
        )

        st.chat_message("user").write(user_input)

        # ADD CONTEXT TO AVOID HALLUCINATION
        top_districts = df.nlargest(5, "Total_2023")[["District", "State", "Total_2023"]].to_string()
        high_growth = df.nlargest(3, "YoY_Growth_2023")[["District", "State", "YoY_Growth_2023"]].to_string()
        total_crimes_2023 = int(df["Total_2023"].sum())
        low_crime = df.nsmallest(3, "Total_2023")[["District", "State", "Total_2023"]].to_string()

        context_prompt = f"""
You are a crime intelligence analyst. Use only the following real data - DO NOT make up information.

REAL DATA CONTEXT:
- Total crimes in India (2023): {total_crimes_2023}
- Total IPC crimes (2023): {int(df['IPC_2023'].sum())}
- Total SLL crimes (2023): {int(df['SLL_2023'].sum())}

TOP CRIME DISTRICTS (2023):
{top_districts}

FASTEST GROWING CRIME AREAS (Year-over-Year %):
{high_growth}

SAFEST DISTRICTS (2023):
{low_crime}

USER QUESTION: {user_input}

RULES:
- Only cite the above real data
- If data doesn't answer the question, say "This specific data is not available in our dataset"
- Be concise and factual (1-2 sentences max)
"""

        direct_answer = answer_from_data(user_input, df)
        
        if direct_answer is not None:
            response = direct_answer
        else:
            with st.spinner("Generating AI summary..."):
                response = generate_ai_insight(context_prompt)

        st.session_state.messages.append(
            {"role":"assistant","content":response}
        )

        st.chat_message("assistant").write(response)
        
#-------------------
#Crowd Control CV
#---------------------
elif page == "Crowd Risk Detection":

    st.header("Crowd Risk Detection")
    st.caption("Computer Vision module for person detection and crowd-risk estimation from uploaded public-scene images")

    uploaded_file = st.file_uploader(
        "Upload a public scene image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_np = np.array(image)

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        # OpenCV HOG person detector
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

        # Resize for more stable detection speed
        resized = cv2.resize(image_np, None, fx=0.8, fy=0.8)
        boxes, weights = hog.detectMultiScale(
            resized,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05
        )

        detected_count = len(boxes)

        # Draw boxes
        output = resized.copy()
        for (x, y, w, h) in boxes:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)

        st.subheader("Detection Output")
        st.image(output, caption=f"Detected persons: {detected_count}", use_container_width=True)

        # Simple crowd-risk heuristic
        if detected_count >= 20:
            risk_level = "High"
        elif detected_count >= 8:
            risk_level = "Medium"
        elif detected_count >= 4:
            risk_level = "Low"
        else:
            risk_level = "No clear pedestrian crowd detected"

        col1, col2 = st.columns(2)
        col1.metric("Detected Persons", detected_count)
        col2.metric("Crowd Risk Level", risk_level)


    
# =====================
# DATASET EXPLORER
# =====================

elif page == "Dataset Explorer":

    st.header("Full Dataset")

    st.dataframe(df)

