import random
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

spark = SparkSession.builder.appName("ModelTraining").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

def generate_data(num_normal, num_anomaly):
    """
    We generate synthetic training data here rather than using a real dataset
    because this pipeline is a simulation. The ranges must match exactly what
    producer.py generates, otherwise the model trains on a different distribution
    than it will encounter in the live stream.
    """
    data = []
    for _ in range(num_normal):
        data.append((random.uniform(1.00, 200.00), random.uniform(0.1, 100.0), 0))
    for _ in range(num_anomaly):
        data.append((random.uniform(2000.00, 10000.00), random.uniform(1000.0, 5000.0), 1))
    return data

"""
A 20:1 normal-to-anomaly ratio reflects the 95/5 split in producer.py,
keeping the training distribution consistent with the live stream
"""
train_df = spark.createDataFrame(generate_data(2000, 100), ["amount", "distance_from_home", "actual_status"])
test_df = spark.createDataFrame(generate_data(500, 25), ["amount", "distance_from_home", "actual_status"])

assembler = VectorAssembler(inputCols=["amount", "distance_from_home"], outputCol="features")
train_df = assembler.transform(train_df)
test_df = assembler.transform(test_df)


# k=2 is fixed because the problem has exactly two known labels: normal and anomaly.
kmeans = KMeans(featuresCol="features", predictionCol="prediction", k=2, seed=42)

"""
Silhouette measures how similar each point is to its own cluster compared
to other clusters. It is the appropriate metric here because we have no
ground truth labels during training as KMeans is unsupervised learning
"""
evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="prediction", metricName="silhouette")

param_grid = (ParamGridBuilder()
              .addGrid(kmeans.maxIter, [10, 20, 50])
              .addGrid(kmeans.tol, [1e-4, 1e-3])
              .build())

cross_val = CrossValidator(estimator=kmeans,
                           estimatorParamMaps=param_grid,
                           evaluator=evaluator,
                           numFolds=3)

print("Running grid search to find the best hyperparameters...")
cv_model = cross_val.fit(train_df)
best_model = cv_model.bestModel

print("Evaluating best model on unseen Test Data...")
predictions = best_model.transform(test_df)

silhouette_score = evaluator.evaluate(predictions)
print(f"Test Data Silhouette Score: {silhouette_score:.4f}")

"""
The confusion matrix uses actual_status (our ground truth) rather than
the status column from the stream, because K-Means is unsupervised and
we need to verify that its cluster IDs align with our known labels
"""
print("\n--- CONFUSION MATRIX ---")
predictions.groupBy("actual_status", "prediction").count().orderBy("actual_status", "prediction").show()


model_path = "kmeans_best_anomaly_model"
best_model.write().overwrite().save(model_path)
print(f"Model saved to: {model_path}")
