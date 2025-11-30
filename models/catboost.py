from catboost import CatBoostClassifier, CatBoostRegressor
import os

class CatBoost():
    def __init__(self, **params):
        """params is a dict"""
        task = params.get('task')
        self.task = task
        
        # 保存初始化参数，以便在加载时使用
        self.params = params 
        
        # 初始时，可以将 model 设置为 None，或者创建一个临时的实例
        self.model = None
        self._fitted = False

    def fit(self, x, y):
        # 在 fit 的时候才真正根据参数创建模型实例
        if self.model is None:
            seed = self.params.get('seed')
            n_estimators = self.params.get('n_estimators')
            learning_rate = self.params.get('learning_rate')
            max_depth = self.params.get('max_depth')
            
            if self.task == "outcome":
                self.model = CatBoostClassifier(random_state=seed, n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, verbose=None, silent=True, allow_writing_files=False, loss_function="CrossEntropy")
            elif self.task == "los":
                self.model = CatBoostRegressor(random_state=seed, n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, verbose=None, silent=True, allow_writing_files=False, loss_function="RMSE")
            else:
                raise ValueError("Task must be either 'outcome' or 'los'.")

        # --- 拟合逻辑保持不变 ---
        if self.task == "outcome":
            self.model.fit(x, y[:, 0])
        elif self.task == "los":
            self.model.fit(x, y[:, 1])
        
        self._fitted = True # 标记为已训练

    def predict(self, x):
        if not self._fitted:
             raise Exception("CatBoost model has not been fitted or loaded yet.")
        
        # --- 预测逻辑保持不变 ---
        if self.task == "outcome":
            return self.model.predict_proba(x)[:, 1]
        elif self.task == "los":
            return self.model.predict(x)
        else:
            raise ValueError("Task must be either 'outcome' or 'los'.")

    def save_model_internal(self, directory, filename="best.json"):
        """Saves the CatBoost model to a file."""
        if not self._fitted:
            print("Warning: Attempting to save a model that has not been fitted.")
            return

        save_path = os.path.join(directory, filename)
        try:
            self.model.save_model(save_path, format="json")
            print(f"CatBoost model saved successfully to {save_path}")
        except Exception as e:
            print(f"Error saving CatBoost model: {e}")
            raise e # 最好将异常抛出

    def load_model_internal(self, directory, filename="best.json"):
        """Loads the CatBoost model from a file."""
        model_path = os.path.join(directory, filename)
        if not os.path.exists(model_path):
             raise FileNotFoundError(f"CatBoost model file not found at {model_path}")
        
        try:
            # 关键步骤：根据任务类型，创建一个全新的、干净的实例
            if self.task == "outcome":
                self.model = CatBoostClassifier()
            elif self.task == "los":
                self.model = CatBoostRegressor()
            
            # 在新实例上加载模型
            self.model.load_model(model_path, format='json')
            self._fitted = True # 标记为已加载
            print(f"CatBoost model loaded successfully from {model_path}")
        except Exception as e:
            # 将具体的加载错误信息打印出来，并重新抛出异常，让上层知道失败了
            print(f"CRITICAL: Failed to load CatBoost model from {model_path}: {e}")
            raise e