"""Shared, importable preprocessing for the notebook and the Gradio app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ['duration_ms', 'danceability', 'energy', 'key', 'loudness', 'mode',
           'speechiness', 'acousticness', 'instrumentalness', 'liveness',
           'valence', 'tempo', 'time_signature']
UNIT = ['danceability', 'energy', 'speechiness', 'acousticness',
        'instrumentalness', 'liveness', 'valence']
RAW_FEATURES = NUMERIC + ['explicit', 'track_genre']
ENGINEERED = ['duration_min', 'log_duration', 'energy_danceability',
              'energy_loudness', 'valence_danceability', 'tempo_energy']


def normalize_inputs(frame):
    """Fixed domain rules only; no sample statistics or target information."""
    x = frame.copy()
    for col in NUMERIC:
        x[col] = pd.to_numeric(x[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for col in UNIT:
        x.loc[~x[col].between(0, 1), col] = np.nan
    for col in ['duration_ms', 'tempo']:
        x.loc[x[col] <= 0, col] = np.nan
    for col, values in [('key', range(-1, 12)), ('mode', [0, 1]),
                        ('time_signature', range(0, 8))]:
        x.loc[~x[col].isin(values), col] = np.nan
    x['explicit'] = (x['explicit'].astype('string').str.strip().str.lower()
                     .map({'true': 1., 'false': 0., '1': 1., '0': 0.,
                           '1.0': 1., '0.0': 0.}).astype(float))
    x['track_genre'] = (x['track_genre'].astype('string').str.strip().str.lower()
                        .replace('', pd.NA).astype(object))
    x['track_genre'] = x['track_genre'].where(pd.notna(x['track_genre']), np.nan)
    return x


class AudioFeatures(TransformerMixin, BaseEstimator):
    """Stateless engineering lives inside each CV pipeline for consistent serving."""
    def __init__(self, engineered=True):
        self.engineered = engineered

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        x = normalize_inputs(X)
        if self.engineered:
            x['duration_min'] = x['duration_ms'] / 60000
            x['log_duration'] = np.log1p(x['duration_min'])
            x['energy_danceability'] = x['energy'] * x['danceability']
            x['energy_loudness'] = x['energy'] * x['loudness']
            x['valence_danceability'] = x['valence'] * x['danceability']
            x['tempo_energy'] = x['tempo'] * x['energy']
        return x


def make_preprocessor(engineered=True, genre=True, explicit=True):
    # Drop raw duration after deriving minutes/log duration, avoiding unit duplicates.
    nums = ([c for c in NUMERIC if c != 'duration_ms'] + ENGINEERED
            if engineered else list(NUMERIC))
    if explicit:
        nums += ['explicit']
    numeric = Pipeline([('impute', SimpleImputer(strategy='median', add_indicator=True,
                                                keep_empty_features=True)),
                        ('scale', StandardScaler())])
    parts = [('numeric', numeric, nums)]
    if genre:
        parts.append(('genre', Pipeline([
            ('impute', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), ['track_genre']))
    return Pipeline([('features', AudioFeatures(engineered)),
                     ('columns', ColumnTransformer(parts, remainder='drop'))])


def make_regressor(model, **kwargs):
    return Pipeline([('preprocess', make_preprocessor(**kwargs)), ('model', model)])


def clean_master(raw):
    required = set(RAW_FEATURES + ['track_id', 'popularity', 'artists'])
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    df = raw.drop(columns=[c for c in raw if c.startswith('Unnamed:')]).copy()
    df['_source_order'] = np.arange(len(df))
    df['track_id'] = df['track_id'].astype('string').str.strip().replace('', pd.NA)
    df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce')
    df = df.dropna(subset=['track_id'])
    # Target-blind selection: lexicographically first genre, then original row order.
    df['_genre_order'] = df['track_genre'].fillna('~unknown').astype(str).str.lower()
    df = (df.sort_values(['track_id', '_genre_order', '_source_order'], kind='stable')
          .drop_duplicates('track_id', keep='first'))
    df = df.loc[df['popularity'].between(0, 100)].copy()
    df = normalize_inputs(df)
    artist = df['artists'].fillna('').astype(str).str.split(';').str[0].str.strip().str.casefold()
    # Missing artist identities must not all be treated as one known artist.
    df['artist_group'] = artist.where(artist.ne(''), 'unknown:' + df['track_id'].astype(str))
    return (df.drop(columns=['_source_order', '_genre_order'])
            .sort_values('track_id').reset_index(drop=True))
