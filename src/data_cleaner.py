import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from sklearn.impute import KNNImputer

class BaseImputer(ABC):
    @abstractmethod
    def impute(self, df: pd.DataFrame):
        pass

class MeanImputer(BaseImputer):
    def impute(self, df: pd.DataFrame):
        return df.fillna(df.mean(numeric_only=True))

class MedianImputer(BaseImputer):
    def impute(self, df: pd.DataFrame):
        return df.fillna(df.median(numeric_only=True))

class KNNImputerHandler(BaseImputer):
    def __init__(self, n_neighbors=5):
        self.imputer = KNNImputer(n_neighbors=n_neighbors)

    def impute(self, df: pd.DataFrame):
        numeric_df = df.select_dtypes(include=[np.number])
        imputed_data = self.imputer.fit_transform(numeric_df)
        return pd.DataFrame(imputed_data, columns=numeric_df.columns)

class BaseOutlierHandler(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame, column: str):
        pass

class IQROutlierHandler(BaseOutlierHandler):
    def handle(self, df: pd.DataFrame, column: str):
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR # مرز پایین
        upper_bound = Q3 + 1.5 * IQR # مرز بالا
        
        return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

class ZScoreOutlierHandler(BaseOutlierHandler):
    def __init__(self, threshold=3):
        self.threshold = threshold

    def handle(self, df: pd.DataFrame, column: str):
        mean = df[column].mean()
        std = df[column].std()
        
        z_scores = (df[column] - mean) / std
        
        return df[np.abs(z_scores) < self.threshold]