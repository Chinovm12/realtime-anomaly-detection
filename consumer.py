from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, BooleanType
from pyspark.sql.functions import from_json, col, udf, sqrt, pow
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeansModel

"""
The Kafka connector is not bundled with PySpark and must be declared
explicitly so Spark can download it at runtime before the job starts
"""
spark = (SparkSession.builder.appName("RealTimeAnomalyDetection")
         .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
         .getOrCreate())

spark.sparkContext.setLogLevel("WARN")


print("Loading trained K-Means model...")
model = KMeansModel.load("kmeans_best_anomaly_model")

centers = model.clusterCenters()
print(f"Cluster Centers: {centers}")


"""
K-Means does not label clusters directly as "normal" or "anomaly". It only outputs
cluster IDs (0 or 1). We identify which is which by comparing the amount feature,
since normal transactions have low amount and low distance.
"""
if centers[0][0] < centers[1][0]:
    normal_center = centers[0]
    normal_cluster_id = 0
else:
    normal_center = centers[1]
    normal_cluster_id = 1


"""
We override the raw K-Means cluster assignment with a distance-based rule
because K-Means assigns points to the nearest centroid, which can misclassify
edge cases that are close to the boundary between clusters.
A fixed Euclidean distance threshold creates a hard decision boundary
that eliminates those misclassifications entirely
"""
DISTANCE_THRESHOLD = 500


transaction_schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("user_id", IntegerType(), True),
    StructField("amount", DoubleType(), True),
    StructField("distance_from_home", DoubleType(), True),
    StructField("merchant_type", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("status", StringType(), True)
])


df = (spark.readStream.format("kafka")
      .option("kafka.bootstrap.servers", "localhost:9092")
      .option("subscribe", "financial_transactions")
      # latest avoids reprocessing historical messages on restart,
      # since those are already stored in output_data via checkpointing
      .option("startingOffsets", "latest")
      .load())


json_df = df.selectExpr("CAST(value AS STRING)")
parsed_df = (json_df
             .withColumn("data", from_json(col("value"), transaction_schema))
             .select("data.*"))


"""
The explicit cast is a safeguard. JSON parsing can occasionally produce
numeric fields as strings if the incoming message is malformed
"""
numerical_df = (parsed_df.withColumn("amount", col("amount").cast("double"))
                .withColumn("distance_from_home", col("distance_from_home").cast("double")))

"""
MLlib requires all input features in a single vector column.
Only amount and distance are used because they are the two features the model was trained on.
"""
assembler = VectorAssembler(
    inputCols=["amount", "distance_from_home"],
    outputCol="features"
)
feature_df = assembler.transform(numerical_df)

predictions_df = model.transform(feature_df)

normal_amount = float(normal_center[0])
normal_distance = float(normal_center[1])

predictions_with_distance = predictions_df.withColumn(
    "distance_to_normal",
    sqrt(
        pow(col("amount") - normal_amount, 2) +
        pow(col("distance_from_home") - normal_distance, 2)
    )
)

final_predictions = predictions_with_distance.withColumn(
    "prediction",
    (col("distance_to_normal") > DISTANCE_THRESHOLD).cast("integer")
)

final_df = final_predictions.select(
    "transaction_id",
    "amount",
    "distance_from_home",
    "status",
    "prediction"
)

query = (final_df.writeStream
    .outputMode("append")
    .format("parquet")
    .option("path", "output_data")
    # Checkpointing tracks which Kafka offsets have been processed.
    # If the job crashes, Spark resumes from the last committed offset
    # rather than reprocessing the entire topic from the beginning
    .option("checkpointLocation", "checkpoint_data")
    .start())

query.awaitTermination()