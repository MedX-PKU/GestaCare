from xgboost import XGBClassifier, XGBRegressor
import xgboost as xgb
import os

class XGBoost():
    def __init__(self, **config):
        """params is a dict
        seed: int, random seed
        n_estimators: int, number of trees
        learning_rate: float, learning rate
        max_depth: int, depth of trees
        """
        task = config['task']
        self.task = task
        seed = config['seed']
        n_estimators = config['n_estimators']
        learning_rate = config['learning_rate']
        max_depth = config['max_depth']
        self.model_params = { 
            'objective': 'binary:logistic' if self.task == 'outcome' else 'reg:squarederror', 
            'eval_metric': 'logloss' if self.task == 'outcome' else 'rmse',
            'n_estimators': config.get('n_estimators', 100),
            'learning_rate': config.get('learning_rate', 0.1),
            'max_depth': config.get('max_depth', 3),
            'use_label_encoder': False 
        }
        self._fitted = False 

        if task == "outcome":
            self.model = XGBClassifier(random_state=seed, n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, verbose=0, eval_metric="aucpr", objective="binary:logistic")
        elif task == "los":
            self.model = XGBRegressor(random_state=seed, n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, verbose=0, eval_metrics="mae", objective="reg:squarederror")
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")

    def fit(self, x, y):
        if self.task == "outcome":
            self.model.fit(x, y[:, 0])
            self._fitted = True 
        elif self.task == "los":
            self.model.fit(x, y[:, 1])
            self._fitted = True 
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")
        return self
    def predict(self, x):
        print(f"DEBUG: In XGBoost wrapper predict(): self._fitted = {self._fitted} (for instance {id(self)})") 

        if not self._fitted and not self._is_loaded_correctly(): 
             raise xgb.core.XGBoostError("XGBoost model has not been fitted or loaded correctly.")
        if self.task == "outcome":
            # return self.model.predict_proba(x)[:, 1],self.model.predict(x) #case study
            return self.model.predict_proba(x)[:, 1] # train/val/test
        elif self.task == "los":
            return self.model.predict(x)
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")
        
    def _is_loaded_correctly(self):
        try:
            booster = self.model.get_booster()
            if booster is not None and len(booster.get_dump()) > 0:
                return True
        except Exception:
            return False
        return False


    def save_model_internal(self, directory_path, filename="xgboost_native.json"):
        if not self._fitted:
            print("Warning: Attempting to save a model that has not been fitted.")

        os.makedirs(directory_path, exist_ok=True)
        model_path = os.path.join(directory_path, filename)
        self.model.save_model(model_path) 
        print(f"Native XGBoost model saved to {model_path}")

    def load_model_internal(self, directory_path, filename="xgboost_native.json"):
        model_path = os.path.join(directory_path, filename)
        if os.path.exists(model_path):
            self.model = xgb.XGBClassifier(**self.model_params) if self.task == 'outcome' else xgb.XGBRegressor(**self.model_params)
            self.model.load_model(model_path) 
            self._fitted = True 
            print(f"DEBUG: XGBoost wrapper load_model_internal: Native model loaded. self._fitted is now {self._fitted} (for instance {id(self)})")
            print(f"Native XGBoost model loaded from {model_path}")
        else:
            raise FileNotFoundError(f"XGBoost native model file not found at {model_path}")