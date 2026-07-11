from src.data_loader import DataLoader, Song
from src.data_cleaner import MeanImputer, MedianImputer, KNNImputerHandler, IQROutlierHandler, ZScoreOutlierHandler
from src.data_visualizer import DataVisualizer
import numpy as np
import pandas as pd
from uuid import uuid4
from time import sleep


def print_outlier_changes(original, updated, target_col, id_column="track_name"):
    RED = "\033[31m"
    RESET = "\033[0m"
    MAX_LEN = 30
    W = 3
    MAX_ROWS = 15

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
    MAX_ROWS = 15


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
    ITALIC = "\033[3m"
    DISABLE = "\033[2m"
    RESET = "\033[0m"
    WAITING = 1

    while True:
        if df is not None:
            DISABLE = RESET
        print("\n" + "="*20 + " Spotify Data Studio & Management System " + "="*20)
        print("1. Load Dataset & View Missing Values Report")
        print(f"{DISABLE}2. Clean Missing Values (Mean / Median / KNN){RESET}")
        print(f"{DISABLE}3. Handle Outliers (IQR / Z-Score){RESET}")
        print(f"{DISABLE}4. Add a New Song to the Dataset (Interactive){RESET}")
        print(f"{DISABLE}5. Calculate Genre Insights & Correlation Matrix{RESET}")
        print(f"{DISABLE}6. Generate Advanced Visualizations (Plots){RESET}")
        print(f"{DISABLE}7. Save data frame to {filepath}{RESET}")
        print(f"{DISABLE}8. show a row{RESET}")
        print("9. Exit")
        print("="*60)

        choice = input("Enter your choice (1-9): ")

        try:
            if df is None and choice not in ('1', '9'):
                raise ValueError("First, load the dataset.")
            if choice == '1':
                df = loader.load_data()
                print("\n--- Missing Values Report ---")
                print(df.isnull().sum())
                sleep(WAITING)
            elif choice == '2':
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
                sleep(WAITING)
            elif choice == '3':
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
                sleep(WAITING)
                visualizer = DataVisualizer(df)
                visualizer.outlier_boxplot(df_before, col)
            elif choice == '4':
                print("\n" + "-"*10 + " Add a New Song (Interactive Input) " + "-"*10)
                track_id = str(uuid4())
                artists = input("Enter Artists (comma separated): ")
                album_name = input("Enter Album Name: ")
                track_name = input("Enter Track Name: ")
                explicit = input("Is it Explicit? (True/False): ").lower() not in ("false", "0", "no")
                popularity = (input(f"{ITALIC}Enter Popularity (0-100): {RESET}"))
                duration_ms = (input(f"{ITALIC}Enter Duration (ms): {RESET}"))                    
                danceability = (input(f"{ITALIC}Enter Danceability (0.0 - 1.0): {RESET}"))
                energy = (input(f"{ITALIC}Enter Energy (0.0 - 1.0): {RESET}"))
                key = (input(f"{ITALIC}Enter Key: {RESET}"))
                loudness = (input(f"{ITALIC}Enter Loudness (dB): {RESET}"))
                mode = (input(f"{ITALIC}Enter Mode (0 or 1): {RESET}"))
                speechiness = (input(f"{ITALIC}Enter Speechiness: {RESET}"))
                acousticness = (input(f"{ITALIC}Enter Acousticness: {RESET}"))
                instrumentalness = (input(f"{ITALIC}Enter Instrumentalness: {RESET}"))
                liveness = (input(f"{ITALIC}Enter Liveness: {RESET}"))
                valence = (input(f"{ITALIC}Enter Valence: {RESET}"))
                tempo = (input(f"{ITALIC}Enter Tempo: {RESET}"))
                time_signature = (input(f"{ITALIC}Enter Time Signature: {RESET}"))
                try:
                    popularity = int(popularity) if popularity else 0
                    duration_ms = int(duration_ms) if duration_ms else 1         
                    danceability = float(danceability) if danceability else 0
                    energy = float(energy) if energy else 0
                    key = int(key) if key else 0
                    loudness = float(loudness) if loudness else 0
                    mode = int(mode) if mode else 0
                    speechiness = float(speechiness) if speechiness else 0
                    acousticness = float(acousticness) if acousticness else 0
                    instrumentalness = float(instrumentalness) if instrumentalness else 0
                    liveness = float(liveness) if liveness else 0
                    valence = float(valence) if valence else 0
                    tempo = float(tempo) if tempo else 0
                    time_signature = int(time_signature) if time_signature else 1
                except ValueError:
                    print("the value should be a number.")
                    continue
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
                print("\n--- Correlation Matrix ---")
                print(df.select_dtypes(include=['number']).corr())
            elif choice == '6':
                visualizer = DataVisualizer(df)
                visualizer.plot_scatter()
                visualizer.plot_correlation()
            elif choice == '7':
                loader.raw_df = df
                loader.save()
                print("dataframe saved seccussfuly.")
            elif choice == '8':
                row = int(input("enter the row index:"))
                print(df.iloc[row])
            elif choice == '9':
                print("Exiting Spotify Data Studio. Goodbye!")
                break
            else:
                print("Invalid choice! Please enter a number between 1 and 8.")
        except FileNotFoundError:
            print("Error: Dataset file not found in 'data/' directory.")
        except ValueError as e:
            print(f"Validation Error: {e}")
        except KeyError as k:
            print(f"The column {k} not exist.")
        except IndexError:
            print(f"the index {row} out of range.")
        except Exception as e:
            print(f"An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()