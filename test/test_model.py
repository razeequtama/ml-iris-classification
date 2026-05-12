import joblib
import numpy as np

model = joblib.load("model/iris_model.pkl")

def test_model_prediction():
    sample = np.array([[5.1, 3.5, 1.4, 0.2]])

    prediction = model.predict(sample)

    assert prediction is not None

    assert len(prediction) == 1

    assert prediction[0] in [0, 1, 2]