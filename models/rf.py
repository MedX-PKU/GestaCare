from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import os
import pickle

class RF():
    def __init__(self, **params):
        """params is a dict
        seed: int, random seed
        n_estimators: int, number of trees
        max_depth: int, depth of trees
        """
        task = params['task']
        self.task = task
        seed = params['seed']
        n_estimators = params['n_estimators']
        max_depth = params['max_depth']
        if task == "outcome":
            self.model = RandomForestClassifier(random_state=seed, n_estimators=n_estimators, max_depth=max_depth, verbose=0)
        elif task == "los":
            self.model = RandomForestRegressor(random_state=seed, n_estimators=n_estimators, max_depth=max_depth, verbose=0)
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")

    def fit(self, x, y):
        if self.task == "outcome":
            self.model.fit(x, y[:, 0])
        elif self.task == "los":
            self.model.fit(x, y[:, 1])
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")
    def predict(self, x):
        if self.task == "outcome":
            return self.model.predict_proba(x)[:, 1]
        elif self.task == "los":
            return self.model.predict(x)
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")
    def save_model_internal(self, directory, filename="best.pkl"):
        """Saves the scikit-learn model using pickle."""
        save_path = os.path.join(directory, filename)
        try:
            with open(save_path, 'wb') as f:
                pickle.dump(self.model, f)
            print(f"Random Forest model saved successfully to {save_path}")
        except Exception as e:
            print(f"Error saving Random Forest model with pickle: {e}")

    def load_model_internal(self, model_path, filename="best.pkl"):
        """Loads the scikit-learn model from a pickle file."""
        try:
            with open(os.path.join(model_path, filename), 'rb') as f:
                self.model = pickle.load(f)
            print(f"Random Forest model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading Random Forest model from {model_path}: {e}")