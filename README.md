# 🎵 Spotify Music Popularity Analysis

A statistical and exploratory data analysis (EDA) project investigating the relationship between Spotify track audio features and music popularity.

## 📌 Project Overview
What makes a track popular on Spotify? This project applies descriptive and inferential statistical methods to Spotify track metadata to uncover patterns across musical attributes—such as **danceability**, **energy**, **valence**, **acousticness**, **loudness**, and **tempo**—and evaluate how strongly they correlate with a song's popularity score.

## 🎯 Key Objectives
- **Data Cleaning & Preprocessing:** Handle missing values, duplicate tracks, and feature scaling/normalization.
- **Exploratory Data Analysis (EDA):** Visualize distributions, skewness, and outliers across audio features and genres.
- **Statistical & Correlation Analysis:** Quantify relationships between audio metrics and popularity using Pearson/Spearman correlation matrices and hypothesis testing (e.g., t-tests, ANOVA).
- **Popularity Insights:** Identify key trends differentiating high-popularity hits from low-popularity tracks.

## 🛠️ Tech Stack
- **Language:** Python
- **Data Manipulation:** Pandas, NumPy
- **Statistical Analysis:** SciPy, Statsmodels
- **Data Visualization:** Matplotlib, Seaborn

## 📂 Repository Structure
```text
Spotify-Music-Popularity-Analysis/
├── dataset/                   # Dataset files (CSV)
├── Spotify_Analysis.ipynb/    # Jupyter Notebooks for EDA and statistical tests
├── Spotify_utils.py           # Utilities required to run the project
├── app.py                     # Application
└── README.md                  # Project documentation
