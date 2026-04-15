import numpy as np
import bentoml
from bentoml.io import NumpyNdarray

# Load the model we just trained
iris_clf_runner = bentoml.sklearn.get("iris_clf:latest").to_runner()

# Create a BentoML service
svc = bentoml.Service("iris_classifier_service", runners=[iris_clf_runner])

# Define an API endpoint
@svc.api(input=NumpyNdarray(), output=NumpyNdarray())
def classify(input_series: np.ndarray) -> np.ndarray:
    # Run predictions
    result = iris_clf_runner.predict.run(input_series)
    return result