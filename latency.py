import joblib
import time
import numpy as np

model = joblib.load("model/iris_model.pkl")

sample = np.array([[5.1, 3.5, 1.4, 0.2]])

start = time.time()

model.predict(sample)

end = time.time()

latency = (end - start) * 1000

print(f"Latency: {latency:.4f} ms")