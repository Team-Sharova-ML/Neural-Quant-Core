import pandas as pd
import lightgbm as lgb
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

class MetaLabelingModel:
    """
    Secondary ML Model to filter primary trade signals.
    Based on Marcos Lopez de Prado's Meta-Labeling.
    """
    def __init__(self):
        self.model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.05)

    def train_walk_forward(self, X: pd.DataFrame, y: pd.Series, n_splits=5):
        """
        Strict Walk-Forward Validation (No Look-Ahead Bias)
        """
        tscv = TimeSeriesSplit(n_splits=n_splits)
        scores = []
        
        for train_index, val_index in tscv.split(X):
            X_train, X_val = X.iloc[train_index], X.iloc[val_index]
            y_train, y_val = y.iloc[train_index], y.iloc[val_index]
            
            self.model.fit(X_train, y_train)
            preds = self.model.predict_proba(X_val)[:, 1]
            score = roc_auc_score(y_val, preds)
            scores.append(score)
            
        return np.mean(scores)

    def predict(self, features: pd.DataFrame):
        return self.model.predict_proba(features)[:, 1]