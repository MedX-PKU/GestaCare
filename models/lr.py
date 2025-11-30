from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.exceptions import NotFittedError
import pickle
import os

class LR():
    def __init__(self, **config):
        self.task = config.get('task')
        seed = config.get('seed', 42)

        self._fitted = False 

        if self.task == "outcome":
            self.model = LogisticRegression(
                random_state=seed, 
                solver='lbfgs',
                max_iter=1000 
            )
        elif self.task == "los":
            self.model = LinearRegression()
        else:
            raise ValueError("Task must be 'outcome' or 'los'.")

    def fit(self, x, y):
        if self.task == "outcome":
            self.model.fit(x, y[:, 0])
        elif self.task == "los":
            self.model.fit(x, y[:, 1])
        else:
            raise ValueError("Task must be 'outcome' or 'los'.")
        
        self._fitted = True
        return self

    def predict(self, x):
        if not self._fitted:
            raise NotFittedError("This LinearModelBaseline instance has not been trained yet. Please call 'fit' before making predictions.")

        if self.task == "outcome":
            return self.model.predict_proba(x)[:, 1]
        elif self.task == "los":
            return self.model.predict(x)
        else:
            raise ValueError("Task must be 'outcome' or 'los'.")

    def save_model_internal(self, directory_path, filename="best.pkl"):
        if not self._fitted:
            print( "Warning: Attempting to save a model that has not been trained yet.")

        os.makedirs(directory_path, exist_ok=True)
        model_path = os.path.join(directory_path, filename)
        
        try:
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            print(f"Scikit-learn model successfully saved to {model_path}")
        except Exception as e:
            print(f"Error occurred while saving model: {e}")

    def load_model_internal(self, directory_path, filename="best.pkl"):
        """
        Load scikit-learn model using pickle.
        """
        model_path = os.path.join(directory_path, filename)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}.")
            
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            self._fitted = True
            print(f"Scikit-learn model successfully loaded from {model_path}.")
        except Exception as e:
            print( f"Error occurred while loading model: {e}")
            raise e