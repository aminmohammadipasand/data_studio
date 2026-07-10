from src.data_loader import DataLoader, Song
from src.data_cleaner import MeanImputer, MedianImputer, KNNImputerHandler, IQROutlierHandler, ZScoreOutlierHandler
from src.data_visualizer import DataVisualizer
import numpy as np
import pandas as pd


def print_outlier_changes(original, updated, target_col, id_column="track_name"):
    RED = "\033[31m"
    RESET = "\033[0m"
    MAX_LEN = 30
    W = 3
    MAX_ROWS = 40

    is_changed = ~np.isclose(original[target_col], updated[target_col], equal_nan=True)

    if not is_changed.any():
        print("No outliers detected in this column.")
        return False

    orig_filtered = original.loc[is_changed]
    upd_filtered = updated.loc[is_changed]


    col_width = dict()
    col_width["idx"] = max(len(str(upd_filtered.index[-1])), len("index")) + W
    col_width["id_col"] = min(max(upd_filtered[id_column].astype(str).map(len).max(), len(id_column)), MAX_LEN) + W
    col_width["val"] = max(len(f"Before_{target_col}"), len(f"After_{target_col}"), 15) + W

    header_idx = f"{"index":<{col_width["idx"]}}"
    header_id = f"{id_column:<{col_width["id_col"]}}"
    header_before = f"{"Before_" + target_col:<{col_width["val"]}}"
    header_after = f"{"After_" + target_col:<{col_width["val"]}}"
    
    print(f"\n{header_idx}{header_id}{header_before}{header_after}")
    print("-" * (col_width["idx"] + col_width["id_col"] + (col_width["val"] * 2)))

    rows_num = len(upd_filtered.index)
    if rows_num > MAX_ROWS:
        upd_filtered = upd_filtered[:MAX_ROWS]
        orig_filtered = orig_filtered[:MAX_ROWS]

    for idx in upd_filtered.index:
        cell_idx = f"{idx:<{col_width["idx"]}}"

        track_name = str(upd_filtered.loc[idx, id_column])
        if len(track_name) > MAX_LEN:
            track_name = track_name[:MAX_LEN - 3] + "..."
        cell_id = f"{track_name:<{col_width["id_col"]}}"
            
        val_before = orig_filtered.loc[idx, target_col]
        val_after = upd_filtered.loc[idx, target_col]
        str_before = f"{val_before:.2f}" if isinstance(val_before, (int, float)) else str(val_before)
        str_after = f"{val_after:.2f}" if isinstance(val_after, (int, float)) else str(val_after)

        cell_before = f"{str_before:<{col_width["val"]}}"        
        cell_after = f"{RED}{str_after:<{col_width["val"]}}{RESET}"

        print(f"{cell_idx}{cell_id}{cell_before}{cell_after}")
    if rows_num > MAX_ROWS:
        for _ in range(3):
            print(f"{".":<{col_width['idx']}}{".":<{col_width['id_col']}}{".":<{col_width['val']}}{".":<{col_width['val']}}")
    print(f"\n{rows_num} Outliers handled in column:'{target_col}'")
    return True


def print_imputed_changes(original, imputed, id_column="track_name"):
    RED = "\033[31m"
    RESET = "\033[0m"
    MAX_LEN = 30
    W = 3
    MAX_ROWS = 3


    numeric_cols = original.select_dtypes(include="number").columns
    nan_numeric = original[numeric_cols].isna()

    changed_rows_mask = nan_numeric.any(axis=1)
    if not changed_rows_mask.any():
        print("No numerical changes found.")
        return False

    changed_numeric_cols = nan_numeric.any(axis=0)
    changed_numeric_cols = changed_numeric_cols[changed_numeric_cols].index

    display_cols = [id_column] + list(changed_numeric_cols)
    imputed_filtered = imputed.loc[changed_rows_mask, display_cols].copy()
    nan_filtered = pd.concat([
        pd.Series(False, index=imputed_filtered.index, name=id_column),
        nan_numeric.loc[changed_rows_mask, changed_numeric_cols]
    ], axis=1)

    col_width = {col: min(max(imputed_filtered[col].astype(str).map(len).max(), len(col)), MAX_LEN) + W for col in display_cols}
    col_width["index"] = len(str(imputed_filtered.index[-1])) + W

    header_str = f"{"index":<{col_width["index"]}}" + "".join(f"{col:<{col_width[col]}}" for col in display_cols)
    print(header_str)
    print("-" * sum(col_width.values()))

    rows_num = len(imputed_filtered.index)
    if rows_num > MAX_ROWS:
        imputed_filtered = imputed_filtered[:MAX_ROWS]

    for idx in imputed_filtered.index:
        row_cells = []
        for col in display_cols:
            val = imputed_filtered.loc[idx, col]
            
            if isinstance(val, (int, float)) and not pd.isna(val):
                val_str = f"{val:.2f}"
            else:
                val_str = str(val)
                if len(val_str) > MAX_LEN:
                    val_str = val_str[:MAX_LEN - 3] + "..."

            padded_val = f"{val_str:<{col_width[col]}}"

            if nan_filtered.loc[idx, col]:
                row_cells.append(f"{RED}{padded_val}{RESET}")
            else:
                row_cells.append(padded_val)
                
        print(f"{idx:<{col_width["index"]}}" + "".join(row_cells))
    
    if rows_num > MAX_ROWS:
        s = f"{".":<{col_width['index']}}"
        for col in display_cols:
            s += f"{".":<{col_width[col]}}"
        for _ in range(3):
            print(s)

    print(f"\n{rows_num} Missing values handled.")
    return True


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
                if df is None: 
                    raise ValueError("First, load the dataset (Option 1).")
                print("Methods: 1. Mean  2. Median  3. KNN")
                m_choice = input("Select method: ")
                if m_choice == '1': 
                    cleaner = MeanImputer()
                elif m_choice == '2': 
                    cleaner = MedianImputer()
                elif m_choice == '3': 
                    cleaner = KNNImputerHandler()
                else: 
                    raise ValueError("Invalid cleaning method.")
                orig_df = df.copy()
                df = cleaner.impute(df)
                print_imputed_changes(orig_df, df)
            elif choice == '3':
                if df is None: 
                    raise ValueError("First, load the dataset.")
                col = input("options(popularity,danceability,energy,key,loudness,mode,speechiness,acousticness,instrumentalness,liveness,valence,tempo,time_signature)\nEnter column name: ")
                print("Methods: 1. IQR  2. Z-Score")
                o_choice = input("Select method: ")
                if o_choice == '1': 
                    handler = IQROutlierHandler()
                elif o_choice == '2': 
                    handler = ZScoreOutlierHandler()
                else: 
                    raise ValueError("Invalid outlier method.")
                df_before = df.copy()
                df = handler.handle(df, col)
                print_outlier_changes(df_before, df, col)
            elif choice == '4':
                print("\n" + "-"*10 + " Add a New Song (Interactive Input) " + "-"*10)
                track_id = input("Enter Track ID: ")
                artists = input("Enter Artists (comma separated): ")
                album_name = input("Enter Album Name: ")
                track_name = input("Enter Track Name: ")
                
                popularity = int(input("Enter Popularity (0-100): "))
                duration_ms = int(input("Enter Duration (ms): "))
                explicit = input("Is it Explicit? (True/False): ").lower() == 'true'
                
                danceability = float(input("Enter Danceability (0.0 - 1.0): "))
                energy = float(input("Enter Energy (0.0 - 1.0): "))
                key = int(input("Enter Key: "))
                loudness = float(input("Enter Loudness (dB): "))
                mode = int(input("Enter Mode (0 or 1): "))
                speechiness = float(input("Enter Speechiness: "))
                acousticness = float(input("Enter Acousticness: "))
                instrumentalness = float(input("Enter Instrumentalness: "))
                liveness = float(input("Enter Liveness: "))
                valence = float(input("Enter Valence: "))
                tempo = float(input("Enter Tempo: "))
                time_signature = int(input("Enter Time Signature: "))
                track_genre = input("Enter Track Genre: ")

                new_song = Song(
                    track_id, artists, album_name, track_name, popularity, 
                    duration_ms, explicit, danceability, energy, key, 
                    loudness, mode, speechiness, acousticness, instrumentalness, 
                    liveness, valence, tempo, time_signature, track_genre
                )

                loader.append_song(new_song)
                print("Song added successfully.")
            elif choice == '5':
                if df is None: 
                    raise ValueError("First, load the dataset.")
                print("\n--- Correlation Matrix ---")
                print(df.select_dtypes(include=['number']).corr())
            elif choice == '6':
                if df is None: 
                    raise ValueError("First, load the dataset.")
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
        except KeyError as k:
            print(f"The column {k} not exist.")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()