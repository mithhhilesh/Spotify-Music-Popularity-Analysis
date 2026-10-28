"""Spotify Sound Lab. Run python app.py beside the artifacts folder."""
import argparse
import html
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import gradio as gr
AUDIO = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness',
         'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms']
UNIT_AUDIO = [c for c in AUDIO if c not in ['loudness', 'tempo', 'duration_ms']]
FEATURES = AUDIO + ['explicit', 'track_genre']
MODEL_NUMERIC = [c for c in AUDIO if c != 'duration_ms'] + [
    'duration_minutes', 'log_duration', 'energy_danceability']
CLUSTER_FEATURES = ['danceability', 'energy', 'acousticness', 'instrumentalness', 'valence']


def clean_audio(frame):
    """Fixed validity rules: no averages learned from data."""
    x = frame.copy()
    for column in AUDIO:
        x[column] = pd.to_numeric(x[column], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for column in UNIT_AUDIO:
        x.loc[~x[column].between(0, 1), column] = np.nan
    for column in ['tempo', 'duration_ms']:
        x.loc[x[column] <= 0, column] = np.nan
    return x


def clean_categories(frame):
    """Accept CSV booleans and app checkboxes."""
    x = frame.copy()
    explicit = x['explicit'].astype('string').str.strip().str.lower()
    mapping = {'true': 'yes', 'false': 'no', 'yes': 'yes', 'no': 'no',
               '1': 'yes', '0': 'no', '1.0': 'yes', '0.0': 'no'}
    x['explicit'] = explicit.map(mapping).astype(object)
    genre = x['track_genre'].astype('string').str.strip().str.lower().replace('', pd.NA)
    x['track_genre'] = genre.astype(object).where(genre.notna(), np.nan)
    x['explicit'] = x['explicit'].where(x['explicit'].notna(), np.nan)
    return x


def add_features(frame):
    """Simple arithmetic; no fitting and no popularity information."""
    x = clean_categories(clean_audio(frame))
    x['duration_minutes'] = x['duration_ms'] / 60000
    x['log_duration'] = np.log1p(x['duration_minutes'])
    x['energy_danceability'] = x['energy'] * x['danceability']
    return x


GREEN = '#16a34a'
UI_ORDER = ['danceability', 'energy', 'valence', 'acousticness', 'instrumentalness',
            'liveness', 'speechiness', 'loudness', 'tempo', 'duration_minutes', 'explicit', 'track_genre']
LABELS = {'danceability': 'Danceability', 'energy': 'Energy', 'valence': 'Musical positivity',
          'acousticness': 'Acoustic sound', 'instrumentalness': 'Instrumental sound',
          'liveness': 'Live recording character', 'speechiness': 'Spoken-word character',
          'loudness': 'Loudness (dB)', 'tempo': 'Tempo (beats per minute)',
          'duration_minutes': 'Duration (minutes)', 'explicit': 'Explicit lyrics', 'track_genre': 'Genre'}
CSS = """
.gradio-container {max-width:1180px !important; margin:auto;}
.hero {background:#102b20; color:white; padding:30px; border-radius:20px; margin-bottom:12px;}
.hero h1 {color:white !important; font-size:36px; margin:12px 0;}
.hero p {color:#d4e8da !important; font-size:16px;}
.badge {display:inline-block; background:#214c32; color:#bbf7d0; border-radius:30px;
        padding:6px 12px; font-size:12px; letter-spacing:1px;}
.stats {display:flex; gap:12px; flex-wrap:wrap; margin:8px 0 20px;}
.stat {flex:1; min-width:150px; padding:18px; border:1px solid #d7e6db;
       background:white; border-radius:14px; color:#153925;}
.stat b {display:block; font-size:27px; color:#153925;}
.stat span {color:#536a5c; font-size:13px;}
.prediction {background:#102b20; color:white; padding:26px; border-radius:18px;}
.prediction h2 {font-size:48px !important; color:#bbf7d0 !important; margin:8px 0 !important;}
.prediction p {color:#d4e8da !important;}
.meter {height:10px; background:#335443; border-radius:20px; overflow:hidden;}
.meter div {height:10px; background:#4ade80;}
"""


def load_project(path='artifacts/spotify_student_bundle.joblib'):
    # Joblib uses pickle: only load project files you created or trust.
    return joblib.load(path)


def overview(bundle, genre):
    data = bundle['reference']
    view = data if genre == 'All genres' else data[data.track_genre.eq(genre)]
    items = [('Reference tracks', f'{len(view):,}'),
             ('Average popularity', f'{view.popularity.mean():.1f} / 100'),
             ('Typical duration', f'{view.duration_minutes.median():.1f} min')]
    cards = '<div class="stats">' + ''.join(
        f'<div class="stat"><span>{label}</span><b>{value}</b></div>' for label, value in items) + '</div>'
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(view.popularity, bins=np.arange(0, 105, 5), color=GREEN, alpha=.85)
    axes[0].set(xlabel='Popularity', ylabel='Tracks', title='How popularity is distributed')
    points = view.sample(n=min(2500, len(view)), random_state=42)
    axes[1].scatter(points.energy, points.danceability, c=GREEN, s=10, alpha=.2)
    axes[1].set(xlabel='Energy', ylabel='Danceability', title='Sound characteristics')
    fig.tight_layout()
    plt.close(fig)
    top = view.nlargest(8, 'popularity')[['track_name', 'artists', 'popularity']].copy()
    top.columns = ['Song', 'Artist(s)', 'Popularity']
    return cards, fig, top


def clusters(bundle, cluster):
    cluster = int(cluster)
    points = bundle['reference'].sample(n=min(5000, len(bundle['reference'])), random_state=42)
    chosen = points.cluster.eq(cluster)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].scatter(points.loc[~chosen, 'pc1'], points.loc[~chosen, 'pc2'],
                    c='#b7c6bd', s=9, alpha=.25, label='Other groups')
    axes[0].scatter(points.loc[chosen, 'pc1'], points.loc[chosen, 'pc2'],
                    c=GREEN, s=10, alpha=.4, label=f'Cluster {cluster}')
    axes[0].set(xlabel='PC1', ylabel='PC2', title='A 2D view of the audio groups')
    axes[0].legend(fontsize=8)
    profile = bundle['cluster_profiles'].loc[cluster, CLUSTER_FEATURES]
    axes[1].barh([LABELS[c] for c in CLUSTER_FEATURES], profile, color=GREEN)
    axes[1].set(xlim=(0, 1), xlabel='Average feature value', title='What this group sounds like')
    fig.tight_layout()
    plt.close(fig)
    text = (f"### Cluster {cluster}: {bundle['cluster_names'][cluster]}\n"
            f"{int(bundle['cluster_profiles'].loc[cluster, 'tracks']):,} training-reference tracks. "
            'These descriptions summarize audio averages; they are not official genres.')
    return text, fig, bundle['cluster_profiles'].reset_index().round(3)


def predict_values(bundle, values):
    inputs = dict(zip(UI_ORDER, values))
    inputs['duration_ms'] = float(inputs.pop('duration_minutes')) * 60000
    row = pd.DataFrame([inputs])[FEATURES]
    score = float(bundle['model'].predict(row)[0])
    cluster = int(bundle['cluster_pipeline'].predict(row)[0])
    return score, cluster


def prediction_card(bundle, values):
    score, cluster = predict_values(bundle, values)
    width = float(np.clip(score, 0, 100))
    card = (f'<div class="prediction"><span>ESTIMATED POPULARITY</span><h2>{score:.1f}</h2>'
            f'<p>Popularity points · usual target range 0–100</p><div class="meter">'
            f'<div style="width:{width}%"></div></div><p>Audio group: Cluster {cluster} · '
            f'{html.escape(bundle["cluster_names"][cluster])}</p></div>')
    note = (f"Model: **{bundle['selected_model']}**. Holdout MAE: **{bundle['test_mae']:.2f} points**. "
            'That is an average observed error, not an uncertainty interval. '
            'The number is the raw prediction; only the visual bar is bounded. '
            'This estimates a dataset snapshot, not future streams or success.')
    return card, note


def make_input(column, defaults, genres):
    value = defaults[column]
    if column == 'track_genre':
        return gr.Dropdown(genres, value=value, label=LABELS[column])
    if column == 'explicit':
        return gr.Checkbox(value=bool(value), label=LABELS[column])
    if column == 'duration_minutes':
        return gr.Number(value=value, minimum=.01, label=LABELS[column])
    low, high, step = (-60, 5, .5) if column == 'loudness' else ((1, 260, 1) if column == 'tempo' else (0, 1, .01))
    return gr.Slider(low, high, value=float(np.clip(value, low, high)), step=step, label=LABELS[column])


def build_app(bundle):
    def show_overview(genre):
        return overview(bundle, genre)

    def show_cluster(cluster):
        return clusters(bundle, cluster)

    def predict(*values):
        return prediction_card(bundle, values)

    theme = gr.themes.Soft(primary_hue='green', neutral_hue='slate')
    with gr.Blocks(theme=theme, css=CSS, title='Spotify Sound Lab', analytics_enabled=False) as demo:
        gr.HTML('<section class="hero"><span class="badge">STATISTICAL INFERENCE LAB: Spotify Music Popularity</span>'
                '<h1>Spotify Sound Lab</h1><p>Explore popularity, discover similar sounds, '
                'and try a song popularity estimate.</p></section>')
        with gr.Tab('Overview'):
            gr.Markdown('Explore **training-reference data**. Genre labels follow the dataset convention.')
            genre = gr.Dropdown(['All genres'] + bundle['genres'], value='All genres', label='Explore a genre')
            cards = gr.HTML()
            overview_plot = gr.Plot()
            top_songs = gr.Dataframe(interactive=False, label='Most popular reference tracks in this selection')
            genre.change(show_overview, genre, [cards, overview_plot, top_songs], api_name='overview')
            demo.load(show_overview, genre, [cards, overview_plot, top_songs])
        with gr.Tab('Song clusters'):
            gr.Markdown('Songs are grouped using audio features. Popularity is not used to create clusters.')
            cluster = gr.Dropdown([(f'Cluster {i}: {name}', i) for i, name in bundle['cluster_names'].items()],
                                  value=0, label='Choose an audio group')
            description = gr.Markdown()
            cluster_plot = gr.Plot()
            with gr.Accordion('Compare all cluster averages', open=False):
                cluster_table = gr.Dataframe(interactive=False)
            cluster.change(show_cluster, cluster, [description, cluster_plot, cluster_table], api_name='clusters')
            demo.load(show_cluster, cluster, [description, cluster_plot, cluster_table])
            gr.Markdown(f"The two plot axes retain {bundle['pca_variance']:.0%} of standardized audio variation. "
                        'Clustering uses the full selected audio space, not the 2D plot.')
        with gr.Tab('Predict popularity'):
            gr.Markdown('### Design a song profile\nAdjust the values, select a genre, then estimate popularity.')
            widgets = []
            with gr.Row():
                with gr.Column(scale=1):
                    for column in UI_ORDER[:6]:
                        widgets.append(make_input(column, bundle['defaults'], bundle['genres']))
                with gr.Column(scale=1):
                    for column in UI_ORDER[6:]:
                        widgets.append(make_input(column, bundle['defaults'], bundle['genres']))
                with gr.Column(scale=1):
                    button = gr.Button('Estimate popularity', variant='primary')
                    card = gr.HTML('<div class="prediction"><p>Your estimate will appear here.</p></div>')
                    note = gr.Markdown('Start with typical training values or create your own song profile.')
            button.click(predict, widgets, [card, note], api_name='predict')
            with gr.Accordion('Understand the inputs and model results', open=False):
                gr.Markdown('Most audio scores range from 0 to 1. Higher valence means more positive musical '
                            'character, not better quality. Explicit refers to lyrical content. '
                            'No account details, track ID or existing popularity score are needed.')
                gr.Dataframe(value=bundle['cv_results'], interactive=False, label='Training-only model comparison')
                gr.Dataframe(value=bundle['test_results'], interactive=False, label='Untouched holdout evaluation')
                gr.Markdown('The holdout contains unseen primary artists. Model selection used training CV. '
                            'Source coverage, selected genre labels, collaborations and aliases limit generalization.')
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Spotify Sound Lab')
    parser.add_argument('--bundle', default='artifacts/spotify_student_bundle.joblib')
    parser.add_argument('--share', action='store_true')
    args = parser.parse_args()
    if not Path(args.bundle).exists():
        raise SystemExit('Run the notebook export section first, or use the supplied trained app bundle.')
    build_app(load_project(args.bundle)).launch(share=args.share)

