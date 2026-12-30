"""MLflow wrapper. MLflow stores this file with the model and runs it inside the serving endpoint."""
import joblib
import mlflow
from mlflow.models import set_model

from inference import predict


class DispatchModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        return predict(self.bundle, model_input)


set_model(DispatchModel())
