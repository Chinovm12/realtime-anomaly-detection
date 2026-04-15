import json
import time
import random
import uuid
from datetime import datetime
from confluent_kafka import Producer
from faker import Faker

TOPIC_NAME = 'financial_transactions'
KAFKA_BOOTSTRAP_SERVERS = 'localhost:9092'

fake = Faker()

def delivery_report(err, msg):
    """
    Kafka produces asynchronously, so delivery success or failure is only
    known through this callback, not at the moment of produce()
    """
    if err is not None:
        print(f"Message delivery failed: {err}")
    else:
        print(f"Delivered to topic {msg.topic()} -> {msg.value().decode('utf-8')}")


producer_config = {'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS}
producer = Producer(producer_config)

def generate_transaction():
    """
    Anomalies are intentionally extreme so the ML model can establish
    clearly separated clusters during training. Subtle anomalies would
    require a more sophisticated model than K-Means (e.g. Isolation Forest)
    """
    if random.random() < 0.95:
        amount = round(random.uniform(1.00, 200.00), 2)
        distance_from_home = round(random.uniform(0.1, 100.0), 2)
        status = "NORMAL"

    else:
        amount = round(random.uniform(2000.00, 10000.00), 2)
        distance_from_home = round(random.uniform(1000.0, 5000.0), 2)
        status = "ANOMALY"

    return {
        "transaction_id": str(uuid.uuid4()),
        "user_id": random.randint(1000, 9999),
        "amount": amount,
        "distance_from_home": distance_from_home,
        "merchant_type": fake.credit_card_provider(),
        "timestamp": datetime.utcnow().isoformat(),
        # Included so the dashboard can compare predictions against true label
        "status": status
    }

print("Starting Sensor Data Producer. Press Ctrl+C to stop.")

try:
    while True:
        data = generate_transaction()
        json_data = json.dumps(data).encode('utf-8')

        producer.produce(topic=TOPIC_NAME, value=json_data, callback=delivery_report)

        # poll(0) is non-blocking. It lets the producer serve delivery report callbacks without pausing the main loop
        producer.poll(0)

        time.sleep(0.5)

except KeyboardInterrupt:
    print("\nStopping producer...")
finally:
    """
    flush() blocks until all buffered messages are confirmed by the broker.
    Without it, messages produced just before Ctrl+C may be silently lost
    """
    producer.flush()
    print("Producer closed.")

