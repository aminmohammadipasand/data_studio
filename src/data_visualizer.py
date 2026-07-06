import matplotlib.pyplot as plt
import seaborn as sns

class DataVisualizer:
    def __init__(self, df):
        self.df = df
        sns.set_theme(style="whitegrid")

    def plot_scatter(self):
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=self.df, x='danceability', y='energy', hue='track_genre', alpha=0.5)
        plt.title("Danceability vs Energy across Genres")
        plt.show()

    def plot_correlation(self):
        plt.figure(figsize=(12, 8))
        corr = self.df.select_dtypes(include=['float64', 'int64']).corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title("Audio Features Correlation Matrix")
        plt.show()
