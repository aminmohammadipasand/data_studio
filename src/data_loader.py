import os
import pandas as pd

class Song:
    def __init__(self, track_id, artists, album_name, track_name,
                 popularity, duration_ms, explicit, danceability,
                 energy, key, loudness, mode, speechiness,
                 acousticness, instrumentalness, liveness, valence,
                 tempo, time_signature, track_genre):
        self.track_id = str(track_id)
        self.artists = str(artists)
        self.album_name = str(album_name)
        self.track_name = str(track_name)
        self.track_genre = str(track_genre)
        self.loudness = float(loudness)
        # fields need validation
        self.popularity = popularity
        self.duration_ms = duration_ms
        self.explicit = explicit
        self.danceability = danceability
        self.energy = energy
        self.key = key
        self.mode = mode
        self.speechiness = speechiness
        self.acousticness = acousticness
        self.instrumentalness = instrumentalness
        self.liveness = liveness
        self.valence = valence
        self.tempo = tempo
        self.time_signature = time_signature

    @staticmethod
    def _validate_range(value, min_v, max_v = float("inf"), field_name=""):
        value = float(value)
        if not (min_v <= value <= max_v):
            raise ValueError(
                f"{field_name} must be between {min_v} & {max_v}. but it's equal to {value} !!"
            )
        return value

    @property
    def danceability(self):
        return self._danceability

    @danceability.setter
    def danceability(self, value):
        self._danceability = self._validate_range(value, 0, 1, "danceability")

    @property
    def energy(self):
        return self._energy

    @energy.setter
    def energy(self, value):
        self._energy = self._validate_range(value, 0, 1, "energy")

    @property
    def speechiness(self):
        return self._speechiness

    @speechiness.setter
    def speechiness(self, value):
        self._speechiness = self._validate_range(value, 0, 1, "speechiness")

    @property
    def acousticness(self):
        return self._acousticness

    @acousticness.setter
    def acousticness(self, value):
        self._acousticness = self._validate_range(value, 0, 1, "acousticness")

    @property
    def instrumentalness(self):
        return self._instrumentalness

    @instrumentalness.setter
    def instrumentalness(self, value):
        self._instrumentalness = self._validate_range(value, 0, 1, "instrumentalness")

    @property
    def liveness(self):
        return self._liveness

    @liveness.setter
    def liveness(self, value):
        self._liveness = self._validate_range(value, 0, 1, "liveness")

    @property
    def valence(self):
        return self._valence

    @valence.setter
    def valence(self, value):
        self._valence = self._validate_range(value, 0, 1, "valence")

    @property
    def popularity(self):
        return self._popularity

    @popularity.setter
    def popularity(self, value):
        self._popularity = self._validate_range(value, 0, 100, "popularity")

    @property
    def key(self):
        return self._key

    @key.setter
    def key(self, value):
        self._key = int(self._validate_range(value, -1, 11, "key"))

    @property
    def duration_ms(self):
        return self._duration_ms

    @duration_ms.setter
    def duration_ms(self, value):
        self._duration_ms = int(self._validate_range(value, 1, field_name="duration_ms"))

    @property
    def tempo(self):
        return self._tempo

    @tempo.setter
    def tempo(self, value):
        self._tempo = self._validate_range(value, 0, field_name="tempo")

    @property
    def time_signature(self):
        return self._time_signature

    @time_signature.setter
    def time_signature(self, value):
        self._time_signature = int(self._validate_range(value, 1, field_name="time_signature"))
    
    @property
    def explicit(self):
        return self._explicit

    @explicit.setter
    def explicit(self, value):
        if isinstance(value, str):
            value = value.strip().lower() not in ("false", "0", "no")
        self._explicit = bool(value)

    def to_dict(self):
        return {
            "track_id": self.track_id, "artists": self.artists,
            "album_name": self.album_name, "track_name": self.track_name,
            "popularity": self.popularity, "duration_ms": self.duration_ms,
            "explicit": self.explicit, "danceability": self.danceability,
            "energy": self.energy, "key": self.key, "loudness": self.loudness,
            "mode": self.mode, "speechiness": self.speechiness,
            "acousticness": self.acousticness, "instrumentalness": self.instrumentalness,
            "liveness": self.liveness, "valence": self.valence, "tempo": self.tempo,
            "time_signature": self.time_signature, "track_genre": self.track_genre,
        }

    def __repr__(self):
        return f"Song('{self.track_name}' - {self.artists}, popularity={self.popularity})"

class DataLoader:
    def __init__(self, filepath):
        self.filepath = filepath
        self.raw_df = None

    def load_data(self):
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"file '{self.filepath}' not found.")

        self.raw_df = pd.read_csv(self.filepath)
        return self.raw_df

    def build_songs(self, df):
        songs = []
        skipped = 0

        for _, row in df.iterrows():
            try:
                song = Song(
                    track_id=row["track_id"], artists=row["artists"],
                    album_name=row["album_name"], track_name=row["track_name"],
                    popularity=row["popularity"], duration_ms=row["duration_ms"],
                    explicit=row["explicit"], danceability=row["danceability"],
                    energy=row["energy"], key=row["key"], loudness=row["loudness"],
                    mode=row["mode"], speechiness=row["speechiness"],
                    acousticness=row["acousticness"],
                    instrumentalness=row["instrumentalness"],
                    liveness=row["liveness"], valence=row["valence"],
                    tempo=row["tempo"], time_signature=row["time_signature"],
                    track_genre=row["track_genre"],
                )
                songs.append(song)
            except (ValueError, TypeError):
                skipped += 1
                continue

        print(f"{len(songs)} song made. ({skipped} row skipped.)")
        return songs

    def append_song(self, song: Song):
        if not isinstance(song, Song):
            raise TypeError("the input must be of type Song")

        new_row = pd.DataFrame([song.to_dict()])

        new_row.to_csv(self.filepath, mode="a", header=False, index=True)

        self.raw_df = pd.concat([self.raw_df, new_row], ignore_index=True)

if __name__ == "__main__":
    dl = DataLoader("data/dataset.csv")
    df = dl.load_data()
    songs = dl.build_songs(df)
    print(songs[:10])
    s = Song(
        "lfdkgher23498hg4r",
        "yas",
        "",
        "baaq",
        "80",
        15 * 60000,
        False,
        0,
        0.4,
        1,
        -10.3445,
        1,
        0.2,
        0.3,
        0.4,
        .3,
        .0034,
        10,
        3,
        "hip-hop"
    )
    dl.append_song(s)
