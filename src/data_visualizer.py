import matplotlib.pyplot as plt
import seaborn as sns
import numpy as pd
from matplotlib.widgets import Button

class DataVisualizer:
    def __init__(self, df):
        self.df = df
        sns.set_theme(style="whitegrid")



    def plot_scatter(self):
        plt.figure(figsize=(20, 12))
        sns.scatterplot(data=self.df, x='danceability', y='energy', hue='track_genre', alpha=0.2)
        plt.title("Danceability vs Energy across Genres")
        plt.show()

    def plot_correlation(self):
        plt.figure(figsize=(24, 16))
        corr = self.df.select_dtypes(include=["number"]).corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Audio Features Correlation Matrix")
        plt.show()
    
    def outlier_boxplot(self, before: pd.DataFrame, col):
        _, axes = plt.subplots(1, 2, figsize=(32, 18))
        minimum = before[col].min()
        maximum = before[col].max()
        sns.boxplot(
            data=before,
            y=col,
            ax=axes[0],
            color="#a12121",
            width=0.4,
        )
        axes[0].set_title(
            f"{col} (Before outlier handling)",
            fontsize=26,
            fontweight="bold",
            pad=25,
        )
        axes[0].set_ylabel(f"{col}")
        axes[0].set_ylim(minimum, maximum)
        axes[0].grid(axis="y", linestyle="-", alpha=0.7)

        sns.boxplot(
            data=self.df,
            y=col,
            ax=axes[1],
            color="#1ea4c2",
            width=0.4,
        )
        axes[1].set_title(
            f"{col} (After outlier handling)",
            fontsize=26,
            fontweight="bold",
            pad=25,
        )
        axes[1].set_ylabel(f"{col}")
        axes[1].set_ylim(minimum, maximum)
        axes[1].grid(axis="y", linestyle="-", alpha=0.7)

        plt.tight_layout()
        plt.show()

