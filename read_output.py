from pyspark.sql import SparkSession

"""
Utility script for manually inspecting the Parquet files written by consumer.py.
Not part of the pipeline itself, used during development to verify that the
streaming output is being saved correctly before connecting the dashboard
"""

spark = SparkSession.builder.appName("ReadOutput").getOrCreate()
df = spark.read.parquet("output_data")

df.show(20, truncate=False)


print(f"Total Transactions: {df.count()}")
print(f"Anomalies Detected: {df.filter(df.prediction == 1).count()}")