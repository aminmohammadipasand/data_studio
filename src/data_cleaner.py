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
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns

        imputed_data = self.imputer.fit_transform(df[numeric_cols])

        imputed_numeric_df = pd.DataFrame(
            imputed_data, 
            columns=numeric_cols, 
            index=df.index
        )

        final_df = pd.concat([imputed_numeric_df, df[non_numeric_cols]], axis=1)

        return final_df[df.columns]

class BaseOutlierHandler(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame, column: str):
        pass

class IQROutlierHandler(BaseOutlierHandler):
    def handle(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        df_cleaned = df.copy()
        
        Q1 = df_cleaned[column].quantile(0.25)
        Q3 = df_cleaned[column].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        df_cleaned[column] = df_cleaned[column].clip(lower=lower_bound, upper=upper_bound)
        
        return df_cleaned

class ZScoreOutlierHandler(BaseOutlierHandler):
    def __init__(self, threshold=3):
        self.threshold = threshold

    def handle(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        df_cleaned = df.copy()
        
        mean = df_cleaned[column].mean()
        std = df_cleaned[column].std()
        
        lower_bound = mean - (self.threshold * std)
        upper_bound = mean + (self.threshold * std)
        
        df_cleaned[column] = df_cleaned[column].clip(lower=lower_bound, upper=upper_bound)
        
        return df_cleaned
