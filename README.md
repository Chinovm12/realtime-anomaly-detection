# 🚨 Real-Time Credit Card Anomaly Detection Pipeline

A production-grade streaming data pipeline that detects fraudulent credit card transactions in real-time using Apache Kafka, PySpark Structured Streaming, and Machine Learning.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Architecture](#-architecture)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Setup Instructions](#-setup-instructions)
- [Running the Pipeline](#-running-the-pipeline)
- [Model Performance](#-model-performance)
- [Dashboard](#-dashboard)
- [Future Improvements](#-future-improvements)

## 📖 Overview

This project simulates a real-world fraud detection system used by banks and payment processors. It demonstrates:

- **Stream Processing**: Ingesting and processing data in real-time
- **Machine Learning**: Unsupervised anomaly detection using K-Means clustering
- **Data Engineering**: Building fault-tolerant, scalable data pipelines
- **MLOps**: Model training, evaluation, hyperparameter tuning, and deployment

### The Problem
Credit card fraud costs billions of dollars annually. Traditional batch processing detects fraud hours or days after it occurs. This pipeline detects anomalies **within seconds** of a transaction occurring.

### The Solution
A streaming ML pipeline that:
1. Ingests transactions from Kafka in real-time
2. Engineers features using PySpark
3. Applies a pre-trained K-Means model with distance-based thresholding
4. Flags anomalies instantly
5. Stores results for analysis and visualization

---

## 🏗 Architecture
Producer (Python) → Kafka (Docker) → PySpark Streaming → Parquet Files → Streamlit Dashboard

| Component | Technology | Purpose |
|-----------|------------|---------|
| Data Generator | Python, Faker | Simulates credit card transactions |
| Message Broker | Apache Kafka (KRaft) | Decouples producers from consumers |
| Stream Processor | PySpark Structured Streaming | Real-time data transformation & ML inference |
| ML Model | K-Means + Distance Threshold | Anomaly detection |
| Storage | Parquet | Columnar storage for analytics |
| Visualization | Streamlit, Plotly | Real-time dashboard |

---

## 🚀 Technologies Used

- **Python 3.11**
- **Apache Kafka 3.7.0** (KRaft mode, no Zookeeper)
- **Apache Spark / PySpark 3.5.0**
- **Docker & Docker Compose**
- **Streamlit**
- **Plotly**
- **Pandas**
- **Faker**

---

## 📁 Project Structure

```
.
├── docker-compose.yml          # Kafka infrastructure
├── producer.py                 # Generates fake transactions
├── consumer.py                 # Streaming + ML inference (PySpark)
├── train_model.py              # Model training & tuning
├── dashboard.py                # Streamlit app
├── read_output.py              # Inspect Parquet outputs
│
├── kmeans_best_anomaly_model/  # Saved ML model
├── output_data/                # Predictions (Parquet)
├── checkpoint_data/            # Spark checkpoints
│
├── architecture.png            # System diagram
└── README.md
```

---

## ⚙️ Setup Instructions

### Prerequisites
- Docker Desktop installed and running
- Python 3.9+ installed
- pip package manager

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/realtime-anomaly-detection.git
cd realtime-anomaly-detection
```

### 2. Start Kafka (Docker)
```bash
docker compose up -d
```

### 3. Install Python Dependencies
```bash
pip install pyspark==3.5.0 confluent-kafka faker streamlit plotly pandas pyarrow
```

### 4. Create the Kafka Topic
```bash
docker exec -it local-kafka kafka-topics.sh --create --topic financial_transactions --bootstrap-server localhost:9092 --partitions 1 --replication-factor 1
```

### 5. Train the ML Model
```bash
python train_model.py
```

## ▶️ Running the Pipeline
Open **three separate terminal windows**:

| Terminal | Command | Description |
|----------|---------|-------------|
| 1 | `python producer.py` | Starts generating transactions |
| 2 | `python consumer.py` | Processes stream & saves predictions |
| 3 | `streamlit run dashboard.py` | Opens the live dashboard |

Then open your browser to `http://localhost:8501`

---

## 📊 Model Performance

The K-Means model with distance-based thresholding achieves:

| Metric | Score |
|--------|-------|
| **Accuracy** | 100% |
| **Precision** | 100% |
| **Recall** | 100% |
| **F1 Score** | 100% |


A distance threshold was used because standard K-Means assigns points to the nearest cluster, 
which can misclassify edge cases. By calculating the Euclidean distance from the "normal" cluster
center and applying a threshold, we create a clear decision boundary that eliminates false negatives.

---

## 📈 Dashboard

The Streamlit dashboard provides:

- **Real-time metrics**: Total transactions, anomalies detected, anomaly rate
- **Model performance**: Accuracy, Precision, Recall, F1 Score
- **Confusion matrix**: TP, FP, FN, TN breakdown
- **Interactive scatter plot**: Visual separation of normal vs anomaly clusters
- **Transaction table**: Recent transactions with prediction correctness

---

## 🧠 Future Improvements

- [ ] Add more features (time of day, merchant category risk scores)
- [ ] Implement Isolation Forest for comparison
- [ ] Deploy to cloud (AWS EMR, Confluent Cloud)
- [ ] Add alerting system (email/Slack notifications for anomalies)
- [ ] Build REST API for model serving

---

## 👤 Author

**Carlos Andres Vasquez Munguia**
- LinkedIn: [Carlos Andres Vasquez Munguia](https://www.linkedin.com/in/carlos-andres-vasquez-munguia-526622227/)
- GitHub: [Carlos A Vasquez](https://github.com/chinovm12)

---







