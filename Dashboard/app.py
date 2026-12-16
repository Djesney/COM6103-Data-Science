import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Page configuration

st.set_page_config(
    page_title="Spotify Data Analysis",
    page_icon="music",
    layout="wide"
)

# Load dataset

project_folder = Path(__file__).resolve().parent.parent

dataset_path = (project_folder / "Dataset" / "spotify_tracks_cleaned.csv")

@st.cache_data
def load_data():
    return pd.read_csv(dataset_path)

try:
    df = load_data()
except FileNotFoundError:
    st.error("Dataset not found")
    st.stop()

# Dashboard navigation




# Dashboard title

st.title("Spotify Music Data Analysis")

st.markdown(
    "Explore Spotify track popularity, music genres "
    "and musical characteristics through data analysis."
)

st.divider()

# Sidebar

st.sidebar.header("Dashboard Filters")

genres = ["All genres"] + sorted(df["track_genre"].dropna().unique().tolist())

selected_genre = st.sidebar.selectbox("Select a music genre", genres)

explicit_filter = st.sidebar.selectbox("Explicit content", ["All tracks", "Explicit only", "Non-explicit only"])

filtered_df = df.copy()

if selected_genre != "All genres":
    filtered_df = filtered_df[filtered_df["track_genre"] == selected_genre]

if explicit_filter == "Explicit only":
    filtered_df = filtered_df[filtered_df["explicit"] == True]

elif explicit_filter == "Non-explicit only":
    filtered_df = filtered_df[filtered_df["explicit"] == False]

if filtered_df.empty:
    st.warning("No tracks match your filters")
    st.stop()

# Performance indicators

st.subheader("Popularity Overview")

total_tracks = len(filtered_df)
average_popularity = filtered_df["popularity"].mean()
highest_popularity = filtered_df["popularity"].max()

c1, c2, c3 = st.columns(3)

c1.metric("Total tracks", f"{total_tracks:,}")

c2.metric("Average Popularity", f"{average_popularity:.2f}")

c3.metric("Highest Popularity", f"{highest_popularity:.0f}")

st.divider()

# Popularity distribution

st.subheader("Popularity Score Distribution")

fig_histogram = px.histogram(
    filtered_df,
    x="popularity",
    nbins=20,
    title="Distribution of Spotify Track Popularity",
    labels={
        "popularity": "Popularity Score",
        "count": "Number of Tracks"
    }
)

fig_histogram.update_layout(template="plotly_white")

st.plotly_chart(fig_histogram, use_container_width=True)

st.divider()

# Genre popularity comparison

st.subheader("Average Popularity by Music Genre")

genre_popularity = (
    filtered_df.groupby("track_genre")["popularity"]
    .mean()
    .reset_index()
    .sort_values("popularity", ascending=False)
    .head(15)
)

fig_genres = px.bar(
    genre_popularity,
    x="track_genre",
    y="popularity",
    title="Top 15 Genres by Average Popularity",
    labels={
        "track_genre": "Music Genre",
        "popularity": "Average Popularity Score"
    }
)

fig_genres.update_layout(template="plotly_white", xaxis_tickangle=45)

st.plotly_chart(fig_genres, use_container_width=True)

st.caption(
    "Popularity scores range from 0 to 100. "
    "These results describe the dataset and don't represent "
    "actual streaming counts."
)