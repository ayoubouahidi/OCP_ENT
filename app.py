import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

st.set_page_config(
    page_title="DTE - Intelligent Maintenance",
    page_icon="⚙️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "processed_data"
MODEL_DIR = BASE_DIR / "models"

@st.cache_data
def load_data():

    events = pd.read_csv(
        DATA_DIR / "events_clean.csv",
        parse_dates=["Date_heure"]
    )

    historical = pd.read_csv(
        DATA_DIR / "historical_clean.csv",
        parse_dates=["Date_heure_evenement"],
        dtype={
            f"Fault_Word_{i}": str
            for i in range(1, 5)
        }
    )

    parameters = pd.read_csv(
        DATA_DIR / "parameters_clean.csv"
    )

    sequences = pd.read_csv(
        DATA_DIR / "sequences.csv"
    )

    anomalies = pd.read_csv(
        DATA_DIR / "anomaly_results.csv",
        parse_dates=["Date_heure_evenement"]
    )

    return events, historical, parameters, sequences, anomalies


@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_DIR / "isolation_forest.pkl")
    return artifact["model"], artifact["features"]


events, historical, parameters, sequences, anomalies = load_data()



st.sidebar.title("⚙️ DriveTech Excellence")

st.sidebar.caption(
    "GH180 Intelligent Maintenance"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Event Analysis",
        "Motor Analysis",
        "AI Anomaly Detection",
        "Parameters"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Prototype d'aide au diagnostic industriel"
)

if page == "Overview":

    st.title("Industrial Maintenance Overview")

    st.markdown(
        "Analyse des données du variateur GH180"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Events", len(events))

    col2.metric(
        "Historical Records",
        len(historical)
    )

    col3.metric(
        "Parameters",
        len(parameters)
    )

    col4.metric(
        "Event Sequences",
        len(sequences)
    )

    st.divider()

    counts = events["Categorie"].value_counts()

    fig = px.bar(
        x=counts.index,
        y=counts.values,
        labels={
            "x": "Catégorie",
            "y": "Nombre d'événements"
        },
        title="Event Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Recorded Events")

    st.dataframe(
        events.sort_values(
            "Date_heure",
            ascending=False
        ).head(20),
        use_container_width=True
    )


elif page == "Event Analysis":

    st.title("Event Analysis")

    categories = sorted(
        events["Categorie"].dropna().unique()
    )

    selected_categories = st.multiselect(
        "Select event categories",
        options=categories,
        default=categories
    )

    filtered = events[
        events["Categorie"].isin(
            selected_categories
        )
    ]

    st.metric(
        "Selected Events",
        len(filtered)
    )

    counts = filtered["Categorie"].value_counts()

    fig = px.bar(
        x=counts.index,
        y=counts.values,
        title="Event Categories",
        labels={
            "x": "Category",
            "y": "Occurrences"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Event Timeline")

    yearly = filtered.groupby(
        filtered["Date_heure"].dt.year
    ).size().reset_index(name="Count")

    fig = px.bar(
        yearly,
        x="Date_heure",
        y="Count",
        title="Events per Year"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Event Details")

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.subheader("Top 10 Recurring Faults")

    faults = filtered[
        filtered["Categorie"].isin(
            ["alarm", "fault", "cell fault"]
        )
    ]

    top_faults = (
        faults["Detail"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_faults.columns = ["Detail", "Count"]

    fig = px.bar(
        top_faults,
        x="Count",
        y="Detail",
        orientation="h"
    )

    st.plotly_chart(fig, use_container_width=True)
elif page == "Motor Analysis":

    st.title("Motor Performance Analysis")

    numeric_cols = [
        "V_Avail_pct",
        "Speed_Demand_pct",
        "Motor_Speed_pct",
        "Torque_Command_pct",
        "Torque_Feedback_pct",
        "Mag_Feedback_pct",
        "Motor_Flux_pct"
    ]

    variable = st.selectbox(
        "Select a variable",
        numeric_cols
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean",
        round(historical[variable].mean(), 2)
    )

    col2.metric(
        "Minimum",
        round(historical[variable].min(), 2)
    )

    col3.metric(
        "Maximum",
        round(historical[variable].max(), 2)
    )

    fig = px.histogram(
        historical,
        x=variable,
        nbins=30,
        title=f"Distribution of {variable}"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.box(
        historical,
        x="Drive_State",
        y=variable,
        color="Drive_State",
        title=f"{variable} by Drive State"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Speed Analysis")

    fig = px.scatter(
        historical,
        x="Speed_Demand_pct",
        y="Motor_Speed_pct",
        color="Drive_State",
        title="Requested Speed vs Actual Speed"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Historical Window Analysis")

    selected_date = st.selectbox(
        "Select an event date",
        historical["Date_heure_evenement"]
        .dropna()
        .sort_values()
        .unique()
    )

    window = historical[
        historical["Date_heure_evenement"]
        == selected_date
    ].sort_values("Record_No")

    fig = px.line(
        window,
        x="Record_No",
        y=[
            "Speed_Demand_pct",
            "Motor_Speed_pct"
        ],
        markers=True,
        title="Motor Speed within Selected Window"
    )

    st.plotly_chart(fig, use_container_width=True)
elif page == "AI Anomaly Detection":

    st.title("AI Anomaly Detection")

    st.info(
        "Model: Isolation Forest — "
        "Unsupervised Machine Learning"
    )

    total = len(anomalies)

    anomaly_count = int(
        anomalies["Anomaly"].sum()
    )

    normal_count = total - anomaly_count

    anomaly_rate = (
        anomaly_count / total * 100
        if total > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test Records", total)

    col2.metric("Normal Records", normal_count)

    col3.metric("Potential Anomalies", anomaly_count)

    col4.metric(
        "Anomaly Rate",
        f"{anomaly_rate:.2f}%"
    )

    st.divider()

    anomalies_view = anomalies.copy()

    anomalies_view["Status"] = (
        anomalies_view["Anomaly"].map({
            0: "Normal",
            1: "Potential Anomaly"
        })
    )

    fig = px.scatter(
        anomalies_view,
        x="Speed_Demand_pct",
        y="Motor_Speed_pct",
        color="Status",
        color_discrete_map={
            "Normal": "steelblue",
            "Potential Anomaly": "red"
        },
        hover_data=[
            "Date_heure_evenement",
            "Anomaly_Score",
            "Drive_State"
        ],
        title="AI Anomaly Detection Results"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        anomalies_view,
        x="Anomaly_Score",
        color="Status",
        nbins=25,
        title="Anomaly Score Distribution"
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="red"
    )

    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Priority Anomalies")

    detected = anomalies_view[
        anomalies_view["Anomaly"] == 1
    ]

    top_anomalies = detected.sort_values(
        "Anomaly_Score",
        ascending=False
    ).head(20)

    st.dataframe(
        top_anomalies[
            [
                "Date_heure_evenement",
                "Record_No",
                "Drive_State",
                "Speed_Error",
                "Torque_Error",
                "Anomaly_Score"
            ]
        ],
        use_container_width=True
    )

    st.warning(
        "Les anomalies détectées nécessitent "
        "une validation par un expert métier. "
        "Elles ne constituent pas des pannes confirmées."
    )
    st.download_button(
        label="Download Anomaly Report",
        data=detected.to_csv(index=False),
        file_name="anomaly_report.csv",
        mime="text/csv"
    )
    st.divider()

    st.subheader("Interactive AI Prediction")

    model, features = load_model()

    input_data = {}

    raw_features = [
        "V_Avail_pct",
        "Speed_Demand_pct",
        "Motor_Speed_pct",
        "Torque_Command_pct",
        "Torque_Feedback_pct",
        "Mag_Feedback_pct",
        "Motor_Flux_pct"
    ]

    with st.form("prediction_form"):

        for feature in raw_features:

            input_data[feature] = st.number_input(
                feature,
                value=float(
                    historical[feature].median()
                )
            )

        submitted = st.form_submit_button(
            "Analyze Observation"
        )

    if submitted:

        input_data["Speed_Error"] = abs(
            input_data["Speed_Demand_pct"]
            - input_data["Motor_Speed_pct"]
        )

        input_data["Torque_Error"] = abs(
            input_data["Torque_Command_pct"]
            - input_data["Torque_Feedback_pct"]
        )

        X_input = pd.DataFrame(
            [input_data]
        )[features]

        prediction = model.predict(X_input)[0]

        score = -model.decision_function(
            X_input
        )[0]

        st.metric(
            "Anomaly Score",
            round(float(score), 4)
        )

        if prediction == -1:

            st.error(
                "Potential anomaly detected"
            )

        else:

            st.success(
                "Observation classified as normal"
            )
elif page == "Parameters":

    st.title("GH180 Configuration Parameters")

    st.metric(
        "Total Parameters",
        len(parameters)
    )

    levels = sorted(
        parameters["Niveau"].dropna().unique()
    )

    selected_levels = st.multiselect(
        "Parameter Levels",
        options=levels,
        default=levels
    )

    filtered = parameters[
        parameters["Niveau"].isin(
            selected_levels
        )
    ]

    search = st.text_input(
        "Search for a parameter"
    )

    if search:

        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                regex=False,
                na=False
            )
        ).any(axis=1)

        filtered = filtered[mask]

    st.dataframe(
        filtered,
        use_container_width=True
    )

    st.caption(
        "Configuration consultable en lecture seule. "
        "Elle ne représente pas nécessairement "
        "la configuration historique du variateur."
    )