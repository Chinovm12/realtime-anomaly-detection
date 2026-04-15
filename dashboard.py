import streamlit as st
import pandas as pd
import plotly.express as px
import os


st.set_page_config(
    page_title="Real-Time Anomaly Detection",
    page_icon="🚨",
    layout="wide"
)

st.title("🚨 Real-Time Credit Card Anomaly Detection")
st.markdown("Live ML-powered fraud detection pipeline")
st.markdown("---")


# A manual refresh button replaces auto-refresh so analysts can study the
# dashboard without the page resetting while they are examining a data point

col_refresh, col_spacer = st.columns([1, 5])
with col_refresh:
    refresh_clicked = st.button("🔄 Refresh Data", type="primary", use_container_width=True)



# Spark creates two kinds of files we must ignore:
# Files starting with "_" are metadata files (_spark_metadata, _common_metadata)
# Zero-byte files are placeholders Spark writes before flushing a batch.
# Reading them before Spark finishes writing raises a Parquet error

def load_data():
    data_path = "output_data"

    if not os.path.exists(data_path):
        return None

    parquet_files = []
    for f in os.listdir(data_path):
        if f.endswith(".snappy.parquet") and not f.startswith("_"):
            full_path = os.path.join(data_path, f)
            if os.path.getsize(full_path) > 0:
                parquet_files.append(full_path)

    if len(parquet_files) == 0:
        return None

    try:
        df = pd.read_parquet(parquet_files)
        return df
    except Exception as e:
        st.error(f"Error reading data: {str(e)}")
        return None

df = load_data()

if df is None or len(df) == 0:
    st.warning("⏳ No data yet. Make sure `producer.py` and `consumer.py` are running, then click **Refresh Data**.")
    st.stop()



# status comes from the producer's ground truth label. We convert it to a
# numeric label here so it can be compared directly against the model's
# integer prediction column
df["actual_label"] = df["status"].apply(lambda x: 1 if x == "ANOMALY" else 0)


total_transactions = len(df)
correct_predictions = len(df[df["actual_label"] == df["prediction"]])
accuracy = (correct_predictions / total_transactions) * 100 if total_transactions > 0 else 0

true_positives = len(df[(df["actual_label"] == 1) & (df["prediction"] == 1)])
false_negatives = len(df[(df["actual_label"] == 1) & (df["prediction"] == 0)])
false_positives = len(df[(df["actual_label"] == 0) & (df["prediction"] == 1)])
true_negatives = len(df[(df["actual_label"] == 0) & (df["prediction"] == 0)])


precision = (true_positives / (true_positives + false_positives) * 100) if (true_positives + false_positives) > 0 else 0
recall = (true_positives / (true_positives + false_negatives) * 100) if (true_positives + false_negatives) > 0 else 0
f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

st.subheader("📊 Transaction Summary")
col1, col2, col3, col4 = st.columns(4)

total_anomalies = len(df[df["prediction"] == 1])
total_normal = len(df[df["prediction"] == 0])
anomaly_rate = (total_anomalies / total_transactions) * 100 if total_transactions > 0 else 0

col1.metric("📊 Total Transactions", f"{total_transactions:,}")
col2.metric("✅ Predicted Normal", f"{total_normal:,}")
col3.metric("🚨 Predicted Anomalies", f"{total_anomalies:,}")
col4.metric("⚠️ Anomaly Rate", f"{anomaly_rate:.2f}%")

st.markdown("---")

st.subheader("🎯 Model Performance")
col5, col6, col7, col8 = st.columns(4)

col5.metric("🎯 Accuracy", f"{accuracy:.2f}%")
col6.metric("🔍 Precision", f"{precision:.2f}%", help="Of predicted anomalies, how many were correct?")
col7.metric("🎣 Recall", f"{recall:.2f}%", help="Of actual anomalies, how many did we catch?")
col8.metric("⚖️ F1 Score", f"{f1_score:.2f}%", help="Balance between Precision and Recall")

st.markdown("---")

st.subheader("🧮 Confusion Matrix")
col_cm1, col_cm2, col_cm3, col_cm4 = st.columns(4)

col_cm1.metric("✅ True Positives", f"{true_positives:,}", help="Anomalies correctly detected")
col_cm2.metric("❌ False Positives", f"{false_positives:,}", help="Normal flagged as Anomaly (False Alarm)")
col_cm3.metric("😰 False Negatives", f"{false_negatives:,}", help="Anomalies MISSED by the model")
col_cm4.metric("✅ True Negatives", f"{true_negatives:,}", help="Normal correctly identified")

st.markdown("---")

st.subheader("📈 Transaction Distribution (Amount vs Distance)")

df["Type"] = df["prediction"].apply(lambda x: "🚨 ANOMALY" if x == 1 else "✅ Normal")

fig = px.scatter(
    df,
    x="amount",
    y="distance_from_home",
    color="Type",
    color_discrete_map={"✅ Normal": "#3498db", "🚨 ANOMALY": "#e74c3c"},
    hover_data=["transaction_id", "status"],
    labels={
        "amount": "Transaction Amount ($)",
        "distance_from_home": "Distance from Home (km)"
    }
)

fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

st.subheader("📋 Recent Transactions")


# tail(20) preserves insertion order, which approximates arrival time
# since Parquet files are written in the order Spark processes each batch
recent_df = df.tail(20)

display_cols = ["transaction_id", "amount", "distance_from_home", "status", "prediction"]
recent_df_display = recent_df[display_cols].copy()

recent_df_display["Correct?"] = recent_df_display.apply(
    lambda row: "✅" if (row["status"] == "ANOMALY" and row["prediction"] == 1) or
                       (row["status"] == "NORMAL" and row["prediction"] == 0)
    else "❌",
    axis=1
)


def highlight_rows(row):
    if row["Correct?"] == "❌":
        return ["background-color: #ffcccc"] * len(row)
    elif row["prediction"] == 1:
        return ["background-color: #ff8e05"] * len(row)
    return [""] * len(row)


styled_df = recent_df_display.style.apply(highlight_rows, axis=1)
st.dataframe(styled_df, use_container_width=True, hide_index=True)

st.markdown("---")

st.subheader("🚨 Recent Anomalies")

# Filtered separately from the main table so analysts can focus on flagged
# transactions without scrolling through normal activity
anomalies_df = df[df["prediction"] == 1].tail(20)

if len(anomalies_df) == 0:
    st.info("No anomalies detected yet.")
else:
    anomalies_df = anomalies_df[display_cols].copy()
    anomalies_df["Correct?"] = anomalies_df.apply(
        lambda row: "✅" if (row["status"] == "ANOMALY" and row["prediction"] == 1) or
                           (row["status"] == "NORMAL"  and row["prediction"] == 0)
        else "❌",
        axis=1
    )

    styled_anomalies = anomalies_df.style.apply(highlight_rows, axis=1)
    st.dataframe(styled_anomalies, use_container_width=True, hide_index=True)


st.markdown("---")
st.caption("💡 Click **Refresh Data** to load the latest transactions from the pipeline.")