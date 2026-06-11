import streamlit as st
import pandas as pd
import plotly.express as px
import json
import ollama
import cv2
import numpy as np
from deepface import DeepFace
import pickle
import os
import uuid
import io
from PIL import Image, ImageFilter, ImageEnhance
from numpy.linalg import norm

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
        "Face Recognition Search",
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
        
# ====================================================
# FACE RECOGNITION SEARCH 
# ====================================================

elif page == "Face Recognition Search":

    st.header("Face Recognition Search")
    st.caption("Register criminals into the database and identify faces in uploaded images")

    # --------------------------------------------------
    # DATABASE HELPERS
    # --------------------------------------------------

    DB_PATH = "faces_db.pkl"

    def load_face_db():
        if os.path.exists(DB_PATH):
            with open(DB_PATH, "rb") as f:
                return pickle.load(f)
        return []

    def save_face_db(db):
        with open(DB_PATH, "wb") as f:
            pickle.dump(db, f)


    def enhance_image(img_bgr):
        h, w = img_bgr.shape[:2]
        if w < 800:
            scale = 800 / w
            img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        img_bgr = cv2.fastNlMeansDenoisingColored(img_bgr, None, 10, 10, 7, 21)
        sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        img_bgr = cv2.filter2D(img_bgr, -1, sharpen_kernel)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        img_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return img_bgr

    def detect_faces_multi_backend(img_path):
        backends = ["retinaface", "mtcnn", "opencv", "ssd"]
        best_result = []
        for backend in backends:
            try:
                result = DeepFace.extract_faces(
                    img_path=img_path,
                    detector_backend=backend,
                    enforce_detection=False,
                    align=True
                )
                valid = [f for f in result if f.get("confidence", 1) > 0.5]
                if len(valid) > len(best_result):
                    best_result = valid
                if len(best_result) >= 1:
                    break
            except Exception:
                continue
        return best_result

    def get_embedding(img_bgr):
        temp_path = f"temp_emb_{uuid.uuid4().hex}.jpg"
        try:
            enhanced = enhance_image(img_bgr.copy())
            cv2.imwrite(temp_path, enhanced)
            result = DeepFace.represent(
                img_path=temp_path,
                model_name="Facenet512",
                detector_backend="retinaface",
                enforce_detection=False
            )
            return result[0]["embedding"]
        except Exception:
            return None
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def best_score_against_person(query_embedding, person):
        best = 0
        q = np.array(query_embedding)
        embeddings = person.get("embeddings", [person.get("embedding")])
        for emb in embeddings:
            if emb is None:
                continue
            db = np.array(emb)
            sim = np.dot(db, q) / (norm(db) * norm(q) + 1e-10)
            score = round(sim * 100, 1)
            if score > best:
                best = score
        return best

    # --------------------------------------------------
    # TABS
    # --------------------------------------------------

    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Register Face",
        "📦 Bulk Upload",
        "🗄️ Manage Database",
        "🔍 Identify Faces"
    ])

    # ==================================================
    # TAB 1 — REGISTER SINGLE PERSON
    # ==================================================
    with tab1:

        st.subheader("Register a Criminal")
        st.caption("Upload up to 3 photos — different angles and lighting improves accuracy.")

        col_form, col_preview = st.columns([1, 1])

        with col_form:
            reg_name  = st.text_input("Full Name", key="reg_name")
            reg_id    = st.text_input("Criminal ID (e.g. CR-001)", key="reg_id")
            reg_crime = st.selectbox("Crime Type", [
                "Murder", "Robbery", "Assault", "Theft",
                "Drug Trafficking", "Cybercrime", "Fraud",
                "Kidnapping", "Other"
            ], key="reg_crime")
            reg_notes = st.text_area("Notes (last seen, description, etc.)", key="reg_notes")
            reg_photos = st.file_uploader(
                "Upload Photos (1–3)",
                type=["jpg","jpeg","png"],
                accept_multiple_files=True,
                key="reg_uploader"
            )

        with col_preview:
            if reg_photos:
                st.caption(f"{len(reg_photos)} photo(s) selected")
                pcols = st.columns(min(len(reg_photos), 3))
                for i, p in enumerate(reg_photos[:3]):
                    with pcols[i]:
                        st.image(p, caption=f"Photo {i+1}", use_container_width=True)

        if st.button("➕ Register to Database", use_container_width=True, key="btn_register"):
            if not reg_name or not reg_id or not reg_photos:
                st.warning("Please fill in Name, Criminal ID and upload at least one photo.")
            elif len(reg_photos) > 3:
                st.warning("Maximum 3 photos allowed.")
            else:
                try:
                    with st.spinner(f"Extracting embeddings from {len(reg_photos)} photo(s)..."):
                        embeddings = []
                        failed = 0
                        for photo in reg_photos:
                            img = Image.open(photo).convert("RGB")
                            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                            emb = get_embedding(img_bgr)
                            if emb is not None:
                                embeddings.append(emb)
                            else:
                                failed += 1

                        if len(embeddings) == 0:
                            st.error("No faces detected in any uploaded photo. Please try clearer images.")
                        else:
                            first_img = Image.open(reg_photos[0]).convert("RGB")
                            first_bgr = cv2.cvtColor(np.array(first_img), cv2.COLOR_RGB2BGR)
                            _, enc = cv2.imencode(".jpg", first_bgr)

                            face_db = load_face_db()
                            face_db.append({
                                "name":       reg_name,
                                "id":         reg_id,
                                "crime":      reg_crime,
                                "notes":      reg_notes,
                                "embeddings": embeddings,
                                "photo":      enc.tobytes()
                            })
                            save_face_db(face_db)

                            msg = f"✅ {reg_name} ({reg_id}) registered with {len(embeddings)} photo(s)."
                            if failed > 0:
                                msg += f" ({failed} skipped — no face detected)"
                            st.success(msg)
                except Exception as e:
                    st.error(f"Registration error: {e}")

    # ==================================================
    # TAB 2 — BULK UPLOAD
    # ==================================================
    with tab2:

        st.subheader("Bulk Register Multiple People")
        st.caption("Upload many photos at once. Name each file as: `FullName_CriminalID.jpg` — e.g. `John_Doe_CR001.jpg`")

        st.info(
            "**File naming format:** `Firstname_Lastname_ID.jpg`\n\n"
            "Examples: `Steve_Jobs_CR001.jpg`, `John_Doe_CR002.jpg`\n\n"
            "The system will group files with the same ID together as multiple photos of one person."
        )

        bulk_crime = st.selectbox("Crime Type (applies to all)", [
            "Murder", "Robbery", "Assault", "Theft",
            "Drug Trafficking", "Cybercrime", "Fraud",
            "Kidnapping", "Other"
        ], key="bulk_crime")

        bulk_notes = st.text_input("Notes (applies to all, optional)", key="bulk_notes")

        bulk_photos = st.file_uploader(
            "Upload All Photos",
            type=["jpg","jpeg","png"],
            accept_multiple_files=True,
            key="bulk_uploader"
        )

        if bulk_photos:
            st.caption(f"{len(bulk_photos)} file(s) selected")

            # Parse filenames → group by ID
            grouped = {}
            parse_errors = []
            for photo in bulk_photos:
                parts = os.path.splitext(photo.name)[0].split("_")
                if len(parts) < 2:
                    parse_errors.append(photo.name)
                    continue
                crim_id   = parts[-1]
                crim_name = " ".join(parts[:-1]).replace("_", " ")
                if crim_id not in grouped:
                    grouped[crim_id] = {"name": crim_name, "photos": []}
                grouped[crim_id]["photos"].append(photo)

            if parse_errors:
                st.warning(f"Could not parse these filenames (skipped): {', '.join(parse_errors)}")

            if grouped:
                st.subheader("Detected Entries")
                for cid, data in grouped.items():
                    st.write(f"**{data['name']}** (ID: `{cid}`) — {len(data['photos'])} photo(s)")

                if st.button("📦 Register All to Database", use_container_width=True, key="btn_bulk"):
                    face_db = load_face_db()
                    success_count = 0
                    fail_count = 0

                    progress = st.progress(0)
                    status   = st.empty()

                    total = len(grouped)
                    for i, (cid, data) in enumerate(grouped.items()):
                        status.text(f"Processing {data['name']}...")
                        embeddings = []

                        for photo in data["photos"]:
                            img = Image.open(photo).convert("RGB")
                            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                            emb = get_embedding(img_bgr)
                            if emb is not None:
                                embeddings.append(emb)

                        if len(embeddings) == 0:
                            fail_count += 1
                        else:
                            first_img = Image.open(data["photos"][0]).convert("RGB")
                            first_bgr = cv2.cvtColor(np.array(first_img), cv2.COLOR_RGB2BGR)
                            _, enc = cv2.imencode(".jpg", first_bgr)

                            face_db.append({
                                "name":       data["name"],
                                "id":         cid,
                                "crime":      bulk_crime,
                                "notes":      bulk_notes,
                                "embeddings": embeddings,
                                "photo":      enc.tobytes()
                            })
                            success_count += 1

                        progress.progress((i + 1) / total)

                    save_face_db(face_db)
                    status.empty()
                    progress.empty()
                    st.success(f"✅ Bulk registration complete: {success_count} registered, {fail_count} failed.")

    # ==================================================
    # TAB 3 — MANAGE DATABASE (view / edit / delete)
    # ==================================================
    with tab3:

        st.subheader("Database Management")

        face_db = load_face_db()

        if len(face_db) == 0:
            st.info("No faces registered yet.")
        else:
            st.caption(f"{len(face_db)} person(s) in database")

            # Search/filter
            search_filter = st.text_input("🔎 Filter by name or ID", key="db_filter")
            filtered_db = [
                (i, p) for i, p in enumerate(face_db)
                if search_filter.lower() in p["name"].lower() or search_filter.lower() in p["id"].lower()
            ] if search_filter else list(enumerate(face_db))

            st.divider()

            for orig_idx, person in filtered_db:

                with st.container(border=True):

                    col_img, col_info, col_actions = st.columns([1, 2, 1])

                    with col_img:
                        db_img = Image.open(io.BytesIO(person["photo"]))
                        st.image(db_img, use_container_width=True)
                        n_photos = len(person.get("embeddings", [person.get("embedding", None)]))
                        st.caption(f"{n_photos} photo(s) registered")

                    with col_info:
                        st.markdown(f"### {person['name']}")
                        st.markdown(f"**ID:** {person['id']}")
                        st.markdown(f"**Crime:** {person['crime']}")
                        st.markdown(f"**Notes:** {person['notes'] or '—'}")

                    with col_actions:

                        # --- EDIT ---
                        with st.expander("✏️ Edit"):
                            new_name  = st.text_input("Name",  value=person["name"],  key=f"edit_name_{orig_idx}")
                            new_id    = st.text_input("ID",    value=person["id"],    key=f"edit_id_{orig_idx}")
                            new_crime = st.selectbox("Crime", [
                                "Murder", "Robbery", "Assault", "Theft",
                                "Drug Trafficking", "Cybercrime", "Fraud",
                                "Kidnapping", "Other"
                            ], index=["Murder","Robbery","Assault","Theft","Drug Trafficking","Cybercrime","Fraud","Kidnapping","Other"].index(person["crime"]) if person["crime"] in ["Murder","Robbery","Assault","Theft","Drug Trafficking","Cybercrime","Fraud","Kidnapping","Other"] else 8,
                            key=f"edit_crime_{orig_idx}")
                            new_notes = st.text_area("Notes", value=person["notes"], key=f"edit_notes_{orig_idx}")

                            # Optional: add more photos
                            extra_photos = st.file_uploader(
                                "Add more photos (optional)",
                                type=["jpg","jpeg","png"],
                                accept_multiple_files=True,
                                key=f"edit_photos_{orig_idx}"
                            )

                            if st.button("💾 Save Changes", key=f"save_{orig_idx}", use_container_width=True):
                                face_db[orig_idx]["name"]  = new_name
                                face_db[orig_idx]["id"]    = new_id
                                face_db[orig_idx]["crime"] = new_crime
                                face_db[orig_idx]["notes"] = new_notes

                                if extra_photos:
                                    with st.spinner("Adding new photos..."):
                                        for photo in extra_photos:
                                            img = Image.open(photo).convert("RGB")
                                            img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                                            emb = get_embedding(img_bgr)
                                            if emb is not None:
                                                face_db[orig_idx].setdefault("embeddings", []).append(emb)

                                save_face_db(face_db)
                                st.success("✅ Saved!")
                                st.rerun()

                        # --- DELETE ---
                        if st.button("🗑️ Delete", key=f"del_{orig_idx}", use_container_width=True, type="primary"):
                            if f"confirm_del_{orig_idx}" not in st.session_state:
                                st.session_state[f"confirm_del_{orig_idx}"] = True
                                st.rerun()

                        if st.session_state.get(f"confirm_del_{orig_idx}"):
                            st.warning(f"Delete **{person['name']}**?")
                            c1, c2 = st.columns(2)
                            with c1:
                                if st.button("Yes", key=f"yes_del_{orig_idx}", use_container_width=True):
                                    face_db.pop(orig_idx)
                                    save_face_db(face_db)
                                    del st.session_state[f"confirm_del_{orig_idx}"]
                                    st.success("Deleted.")
                                    st.rerun()
                            with c2:
                                if st.button("No", key=f"no_del_{orig_idx}", use_container_width=True):
                                    del st.session_state[f"confirm_del_{orig_idx}"]
                                    st.rerun()

            st.divider()
            st.subheader("⚠️ Danger Zone")
            if st.button("🗑️ Clear Entire Database", use_container_width=True):
                if "confirm_clear" not in st.session_state:
                    st.session_state["confirm_clear"] = True
                    st.rerun()

            if st.session_state.get("confirm_clear"):
                st.error("This will delete ALL registered faces. Are you sure?")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Yes, clear all", key="yes_clear", use_container_width=True):
                        save_face_db([])
                        del st.session_state["confirm_clear"]
                        st.success("Database cleared.")
                        st.rerun()
                with c2:
                    if st.button("Cancel", key="no_clear", use_container_width=True):
                        del st.session_state["confirm_clear"]
                        st.rerun()

    # ==================================================
    # TAB 4 — IDENTIFY FACES
    # ==================================================
    with tab4:

        st.subheader("Identify Faces in an Image")
        st.caption("Upload any image — crowd, CCTV frame, photo. Matched faces will be highlighted in green.")

        face_db = load_face_db()

        if len(face_db) == 0:
            st.warning("Database is empty. Please register at least one face first.")
        else:
            search_photo = st.file_uploader(
                "Upload Image to Scan",
                type=["jpg","jpeg","png"],
                key="search_uploader"
            )

            if search_photo:

                temp_search   = f"temp_search_{uuid.uuid4().hex}.jpg"
                temp_enhanced = f"temp_enhanced_{uuid.uuid4().hex}.jpg"

                try:
                    with st.spinner("Enhancing image and scanning for faces..."):

                        img = Image.open(search_photo).convert("RGB")
                        img_np_orig  = np.array(img)
                        img_bgr_orig = cv2.cvtColor(img_np_orig, cv2.COLOR_RGB2BGR)
                        img_bgr_enhanced = enhance_image(img_bgr_orig.copy())

                        cv2.imwrite(temp_search,   img_bgr_orig)
                        cv2.imwrite(temp_enhanced, img_bgr_enhanced)

                        detected_faces = detect_faces_multi_backend(temp_enhanced)

                        orig_h, orig_w = img_bgr_orig.shape[:2]
                        enh_h,  enh_w  = img_bgr_enhanced.shape[:2]
                        scale_x = orig_w / enh_w
                        scale_y = orig_h / enh_h

                        matches_found = []

                        for face_obj in detected_faces:

                            facial_area = face_obj["facial_area"]
                            x = max(0, int(facial_area["x"] * scale_x))
                            y = max(0, int(facial_area["y"] * scale_y))
                            w = int(facial_area["w"] * scale_x)
                            h = int(facial_area["h"] * scale_y)

                            if w < 20 or h < 20:
                                continue

                            ex = max(0, int(facial_area["x"]))
                            ey = max(0, int(facial_area["y"]))
                            ew = int(facial_area["w"])
                            eh = int(facial_area["h"])
                            face_crop_enhanced = img_bgr_enhanced[ey:ey+eh, ex:ex+ew]

                            if face_crop_enhanced.size == 0:
                                continue

                            face_crop_path = f"temp_face_{uuid.uuid4().hex}.jpg"
                            cv2.imwrite(face_crop_path, face_crop_enhanced)

                            try:
                                face_result = DeepFace.represent(
                                    img_path=face_crop_path,
                                    model_name="Facenet512",
                                    detector_backend="skip",
                                    enforce_detection=False
                                )
                                face_embedding = face_result[0]["embedding"]
                            except Exception:
                                os.remove(face_crop_path)
                                continue

                            os.remove(face_crop_path)

                            best_match = None
                            best_score = 0

                            for person in face_db:
                                score = best_score_against_person(face_embedding, person)
                                if score > best_score:
                                    best_score = score
                                    best_match = person

                            if best_score >= 50 and best_match is not None:
                                matches_found.append({
                                    "person":    best_match,
                                    "score":     best_score,
                                    "bbox":      (x, y, w, h),
                                    "face_crop": img_np_orig[y:y+h, x:x+w].copy()
                                })

                        for f in [temp_search, temp_enhanced]:
                            if os.path.exists(f):
                                os.remove(f)

                    # Draw boxes
                    output_img = img_bgr_orig.copy()

                    for match in matches_found:
                        x, y, w, h = match["bbox"]
                        score = match["score"]
                        name  = match["person"]["name"]

                        cv2.rectangle(output_img, (x, y), (x+w, y+h), (0, 255, 0), 3)
                        label = f"{name} {score}%"
                        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(output_img, (x, max(y-30, 0)), (x+lw+6, max(y, 30)), (0, 255, 0), -1)
                        cv2.putText(output_img, label, (x+3, max(y-8, 18)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                    output_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)

                    st.subheader("Scan Result")
                    st.image(output_rgb, use_container_width=True)

                    if len(matches_found) == 0:
                        st.info("No matches found in the database.")
                        st.caption("Tip: register more photos of the same person from different angles.")
                    else:
                        st.subheader(f"🚨 {len(matches_found)} Match(es) Found")

                        for match in sorted(matches_found, key=lambda x: x["score"], reverse=True):
                            person     = match["person"]
                            score      = match["score"]
                            st.metric("Match Score", f"{score}%")

                            with st.container(border=True):
                                col_detected, col_registered, col_info = st.columns([1, 1, 2])

                                with col_detected:
                                    st.caption("Detected Face")
                                    st.image(match["face_crop"], use_container_width=True)

                                with col_registered:
                                    st.caption("Registered Photo")
                                    db_img = Image.open(io.BytesIO(person["photo"]))
                                    st.image(db_img, use_container_width=True)

                                with col_info:
                                    st.markdown(f"### {person['name']}")
                                    st.markdown(f"**Criminal ID:** {person['id']}")
                                    st.markdown(f"**Crime Type:** {person['crime']}")
                                    st.markdown(f"**Notes:** {person['notes']}")
                                    st.divider()
                                    st.markdown(f"**Match Score:** `{score}%`")

                except Exception as e:
                    st.error(f"Error processing image: {e}")
                    for f in os.listdir("."):
                        if f.startswith(("temp_search", "temp_enhanced", "temp_reg", "temp_face", "temp_emb")):
                            try:
                                os.remove(f)
                            except:
                                pass
# =====================
# DATASET EXPLORER
# =====================

elif page == "Dataset Explorer":

    st.header("Full Dataset")

    st.dataframe(df)

