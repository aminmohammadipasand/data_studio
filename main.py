import os
from src.data_loader import DataLoader, Song
from src.data_cleaner import MeanImputer, MedianImputer, KNNImputerHandler, IQROutlierHandler, ZScoreOutlierHandler
from src.data_visualizer import DataVisualizer

def main():
    filepath = "data/dataset.csv"
    loader = DataLoader(filepath)
    df = None

    while True:
        print("\n" + "="*20 + " Spotify Data Studio & Management System " + "="*20)
        print("1. Load Dataset & View Missing Values Report")
        print("2. Clean Missing Values (Mean / Median / KNN)")
        print("3. Handle Outliers (IQR / Z-Score)")
        print("4. Add a New Song to the Dataset (Interactive)")
        print("5. Calculate Genre Insights & Correlation Matrix")
        print("6. Generate Advanced Visualizations (Plots)")
        print("7. Exit")
        print("="*60)

        choice = input("Enter your choice (1-7): ")

        try:
            if choice == '1':
                df = loader.load_data()
                print("\n--- Missing Values Report ---")
                print(df.isnull().sum())
            elif choice == '2':
                if df is None: raise ValueError("First, load the dataset (Option 1).")
                print("Methods: 1. Mean  2. Median  3. KNN")
                m_choice = input("Select method: ")
                if m_choice == '1': cleaner = MeanImputer()
                elif m_choice == '2': cleaner = MedianImputer()
                elif m_choice == '3': cleaner = KNNImputerHandler()
                else: raise ValueError("Invalid cleaning method.")
                
                df = cleaner.impute(df)
                print("Missing values handled.")
            elif choice == '3':
                if df is None: raise ValueError("First, load the dataset.")
                col = input("Enter column name (e.g., popularity): ")
                print("Methods: 1. IQR  2. Z-Score")
                o_choice = input("Select method: ")
                if o_choice == '1': handler = IQROutlierHandler()
                elif o_choice == '2': handler = ZScoreOutlierHandler()
                else: raise ValueError("Invalid outlier method.")
                
                df = handler.handle(df, col)
                print(f"Outliers handled in {col}.")
            elif choice == '4':
                track_id = input("Track ID: ")
                artists = input("Artists: ")
                track_name = input("Track Name: ")
                pop = int(input("Popularity (0-100): "))
                new_song = Song(track_id=track_id, artists=artists, album_name="", 
                                track_name=track_name, popularity=pop, duration_ms=200000, 
                                explicit=False, danceability=0.5, energy=0.5, key=1, 
                                loudness=-5.0, mode=1, speechiness=0.05, acousticness=0.1, 
                                instrumentalness=0.0, liveness=0.1, valence=0.5, tempo=120.0, 
                                time_signature=4, track_genre="pop")
                loader.song_append(new_song)
                print("Song added successfully.")
            elif choice == '5':
                if df is None: raise ValueError("First, load the dataset.")
                print("\n--- Correlation Matrix ---")
                print(df.select_dtypes(include=['number']).corr())
            elif choice == '6':
                if df is None: raise ValueError("First, load the dataset.")
                visualizer = DataVisualizer(df)
                visualizer.plot_scatter()
                visualizer.plot_correlation()
            elif choice == '7':
                print("Exiting Spotify Data Studio. Goodbye!")
                break
            else:
                print("Invalid choice! Please enter a number between 1 and 7.")

        except FileNotFoundError:
            print("Error: Dataset file not found in 'data/' directory.")
        except ValueError as e:
            print(f"Validation Error: {e}")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()