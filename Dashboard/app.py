import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Page configuration

st.set_page_config(
    page_title="Spotify Data Analysis",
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

t1, t2, t3, t4, t5 = st.tabs([
    "Popularity Overview",
    "Genre Analysis",
    "Audio Characteristics",
    "Machine Learning",
    "Ethics & Limitations"
])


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


# Tab 1

with t1:
    
    st.title("Spotify Music Data Analysis")

    st.markdown(
        "Explore Spotify track popularity, music genres "
        "and musical characteristics through data analysis."
    )

    st.divider()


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

# tab 2

with t2:

    st.title("Music Genre Analysis")

    st.markdown(
        "Explore how average Spotify popularity scores "
        "differ across music genres."
    )

    st.divider()


    genre_popularity = (
        filtered_df.groupby("track_genre")["popularity"]
        .mean()
        .reset_index()
        .sort_values("popularity", ascending=False)
    )

    highest_genre = genre_popularity.iloc[0]
    lowest_genre = genre_popularity.iloc[-1]

    c1, c2 = st.columns(2)

    c1.metric(
        "Highest Popularity Genre", highest_genre["track_genre"].title(), f"{highest_genre['popularity']:.2f} average score")

    c2.metric("Lowest Popularity Genre", lowest_genre["track_genre"].title(), f"{lowest_genre['popularity']:.2f} average score")

    st.divider()

    st.subheader("Compare Music Genres")

    selected_genres = st.multiselect("Choose genres to compare", options=sorted(genre_popularity["track_genre"].tolist()), default=genre_popularity.head(5)["track_genre"].tolist())

    if selected_genres:

        comparison_data = genre_popularity[genre_popularity["track_genre"].isin(selected_genres)].sort_values("popularity", ascending=True)

        fig_comparison = px.bar(
                comparison_data,
                x="popularity",
                y="track_genre",
                orientation="h",
                title="Average Popularity by Selected Genre",
                labels={
                    "popularity": "Average Popularity Score",
                    "track_genre": "Music Genre",
                },
                text="popularity"
        )

        fig_comparison.update_traces(texttemplate="%{text:.1f}", textposition="outside")

        fig_comparison.update_layout(template="plotly_dark", yaxis_title="", xaxis_title="Average Popularity Score" )

        st.plotly_chart(fig_comparison, use_container_width=True)

    else:
        st.info("Select at least one genre")

    st.divider()

    # Top and bottom 15 genres

    st.subheader("Popularity Rankings")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("Top 15 Genres")

        top_genres = genre_popularity.head(15)

        fig_top = px.bar(
            top_genres.sort_values("popularity"),
            x="popularity",
            y="track_genre",
            orientation="h",
            labels={
                "popularity": "Average Popularity",
                "track_genre": "Genre"
            }
        )

        fig_top.update_layout(template="plotly_dark", yaxis_title="")

        st.plotly_chart(fig_top, use_container_width=True)

    with c2:
    
            st.markdown("Bottom 15 Genres")
    
            bottom_genres = genre_popularity.tail(15)
    
            fig_bottom = px.bar(
                bottom_genres.sort_values("popularity"),
                x="popularity",
                y="track_genre",
                orientation="h",
                labels={
                    "popularity": "Average Popularity",
                    "track_genre": "Genre"
                }
            )
    
            fig_bottom.update_layout(template="plotly_dark", yaxis_title="")
    
            st.plotly_chart(fig_bottom, use_container_width=True)

    st.divider()

    # Key findings

    st.subheader("Key Findings")

    st.markdown(
        f"""
        - **{highest_genre["track_genre"].title()}** has the highest average popularity score at **{highest_genre["popularity"]:.2f}**.
        
        - **{lowest_genre["track_genre"].title()}** has the lowest average popularity score at **{lowest_genre["popularity"]:.2f}**.
        
        - Average popularity scores vary between genres in this dataset.

        - These differences don't establish that genre directly causes changes in popularity.
        """
    )

with t3:

    st.title("Audio Characteristics")

    st.markdown(
        "Explore how musical characteristics such as danceability, "
        "energy and acousticness relate to Spotify popularity."
    )

    st.divider()

    # Audio feature explorer

    st.subheader("Explore Audio Features")

    audio_features = [
        "danceability",
        "energy",
        "valence",
        "acousticness",
        "instrumentalness",
        "speechiness",
        "liveness",
        "loudness",
        "tempo"
    ]

    selected_feature = st.selectbox("Choose an audio characteristic", audio_features)

    # Sample tracks to keep chart interactive

    chart_data = filtered_df.sample(
        n=min(5000, len(filtered_df)),
        random_state=42
    )

    fig_feature = px.scatter(
        chart_data,
        x=selected_feature,
        y="popularity",
        opacity=0.4,
        title=f"{selected_feature.title()} vs Track Poplarity",
        labels={
            selected_feature: selected_feature.title(),
            "popularity": "Popularity Score"
        }
    )

    fig_feature.update_layout(template="plotly_dark")

    st.plotly_chart(fig_feature, use_container_width=True)

    st.caption(
        "The scatter plot uses a random sample of up to 5000 "
        "songs for visualization."
    )

    st.divider()

    # Correlation heatmap

    st.subheader("Audio Feature Correlation")

    correlation_featrues = [
        "popularity",
        "danceability",
        "energy",
        "valence",
        "acousticness",
        "instrumentalness",
        "speechiness",
        "liveness",
        "loudness",
        "tempo"
    ]

    correlation_matrix = filtered_df[correlation_featrues].corr()

    fig_heatmap = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Correlation Between Popularity and Audio Features"
    )

    fig_heatmap.update_layout(template="plotly_dark")

    st.plotly_chart(fig_heatmap, use_container_width=True)

    st.caption(
        "Correlation values range from -1 to 1. "
        "Values closer to 0 indicate weaker linear relationships. "
        "Correlation doesn't establish the main causation."
    )

    st.divider()

    # Explicit vs Non-Explicit comparison

    st.subheader("Explicit vs Non-Explicit Tracks")

    explicit_comparison = (filtered_df.groupby("explicit")["popularity"].agg(["mean", "median", "count"]).reset_index())

    c1, c2 = st.columns(2)

    non_explicit_stats = explicit_comparison[explicit_comparison["explicit"] == False]

    explicit_stats = explicit_comparison[explicit_comparison["explicit"] == True]

    if not non_explicit_stats.empty:
        c1.metric("Non-Explicit Average", f"{non_explicit_stats.iloc[0]['mean']:.2f}")

    if not explicit_stats.empty:
            c2.metric("Explicit Average", f"{explicit_stats.iloc[0]['mean']:.2f}")

    fig_explicit = px.box(
         filtered_df,
         x="explicit",
         y="popularity",
         color="explicit",
         title="Popularity of Explicit vs Non-Explicit Tracks",
         labels={
              "explicit": "Explicit Content",
              "popularity": "Popularity Score"
         }
    )

    fig_explicit.update_layout(template="plotly_dark")

    st.plotly_chart(fig_explicit, use_container_width=True)

    st.caption(
         "The box plot compares the distribution of popularity "
         "scores between explicit and non-explicit songs."
    )

    st.divider()

    # Key findings

    st.subheader("Key Findings")

    popularity_correlations = (correlation_matrix["popularity"].drop("popularity").sort_values(key=abs, ascending=False))

    strongest_feature = popularity_correlations.index[0]
    strongest_correlation = popularity_correlations.iloc[0]

    
    st.markdown(
        f"""
        - **{strongest_feature.title()}** has the strongest linear correlation with popularity amonng the selected audio features, with a correlation of **{strongest_correlation:.3f}**.
            
        - The correlation heatmap shows that some audio characteristics have stronger relationships with one another than with popularity.
    
        - Explicit and non-explicit tracks can be compared using their average popularity and score distributions.
    
        - Correlation and differences between groups don't show that a musical characteristic directly causes popularity.
        """
    )

with t4:

    st.title("Machine Learning Analysis")

    st.markdown(
        "Explore how machine learning models can predict "
        "Spotify track popularity using musical characteristics."
    )

    st.divider()

    st.subheader("Model Performance Comparison")

    st.markdown(
        "4 machine learning approaches were evaluated "
        "to investigate how accurately track popularity "
        "could be predicted."
    )

    model_results = pd.DataFrame({
        "Model": [
            "Linear Regression - Audio Only",
            "Linear Regression - with Genre",
            "Random Forest - Audio Only",
            "Random Forest - with Genre"
        ],
        "MAE": [18.5908, 18.9311, 12.7906, 15.9492],
        "RMSE": [22.1538, 22.3662, 16.5306, 20.1675],
        "R-squared": [0.0216, 0.0027, 0.4549, 0.1892]
    })

    st.dataframe(model_results, use_container_width=True)

    st.divider()

    st.subheader("Comparing Model Performance")

    fig_model = px.bar(
        model_results,
        x="Model",
        y="R-squared",
        title="R-squared Score by Machine Learning Model",
        text="R-squared"
    )

    fig_model.update_traces(texttemplate="%{text:.3f}", textposition="outside")

    fig_model.update_layout(template="plotly_dark", xaxis_title="Machine Learning Model", yaxis_title="R-squared Score", yaxis_range=[0, 0.55])

    st.plotly_chart(fig_model, use_container_width=True)

    st.divider()

    # Key Findings

    st.subheader("Key Findings")

    st.markdown(
        """
        - **Random Forest - Audio Only** achieved the best performance, with an R-squared socre of 0.455.

        - Linear Regression performed poorly, with R-squared scores close to 0.

        - Adding genre information rediced the performance of both machine learning approaches.

        - Random Forest was better suited to this dataset than Linear Regression.
        """
    )

    st.info(
        "An R-squared socre of 0.455 means the best model "
        "explained roughly 45.5 percent of the variation "
        "in popularity scores on the test dataset"
    )

    st.divider()

    # Feature Importance Chart

    st.subheader("Random Forest Feature Importance")

    feature_importance = pd.DataFrame({
        "Feature": [
            "acousticness",
            "duration_ms",
            "danceability",
            "tempo",
            "valence",
            "speechiness",
            "loudness",
            "energy",
            "liveness",
            "instrumentalness",
            "key",
            "mode"
        ],
        "Importance": [
            0.108,
            0.104,
            0.100,
            0.100,
            0.099,
            0.096,
            0.091,
            0.089,
            0.081,
            0.074,
            0.037,
            0.009
        ]
    })

    fig_importance = px.bar(
        feature_importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Features Influencing Random Forest Predictions"
    )

    fig_importance.update_layout(
        template="plotly_dark",
        xaxis_title="Importance Score",
        yaxis_title="Audio Feature"
    )

    st.plotly_chart(fig_importance, use_container_width=True)

    st.caption(
        "Feature importance indicates how much each feature "
        "contributes to the Random Forest model's predictions. "
        "It doesn't show a casual relationship with popularity."
    )

with t5:

    st.title("Ethics & Limitations")

    st.markdown(
        "Consider the ethical, legal and practical limitations "
        "of analysing Spotify music data and using machine learning."
    )

    st.divider()

    st.subheader("Dataset Source & Licensing")

    st.markdown(
        """
        - **Dataset:** Spotify Tracks Dataset - Cleaned.
        - **Source:** Hugging Face.
        - **Content** Track metadata, popularity scores, genres and musical audio characteristics.
        - **Licensing** The dataset is listed under the CDLA-Sharing license.
        """
    )

    st.divider()

    st.subheader("Ethical & Privacy Considerations")

    st.markdown(
        """
        - The analysis uses music track information rather than private listener information or personal listening histories.
        -Popularity scores shouldn't be treated as actual streaming counts or a direct measure of musical quality.
        - Dataset information should be represented accurately without misleading information
        -The dataset souce and licensing conditions should be acknowledged where it is needed.
        """
    )

    st.divider()

    st.subheader("Equality, Diversity & Potential Bias")

    st.markdown(
        """
        - Music popularity can vary between genres, cultures and different audiences.
        - Some genres or artists may be more represented than others in this dataset.
        - Popularity scores may reflect differences in audience exposure and platform activity rather than the quality of the music.
        - Machine learning predictions could favour patterns found in more represented types of music.
        - The dataset shouldn't be assumed to represent every culture or community equally.
        """
    )

    st.divider()

    st.subheader("Limitations")

    st.markdown(
        """
        - Spotify popularity scores can change over time and don't represent actual streaming counts.
        - The dataset provides a snapshot of a track and might not reflect on the current popularity of the song.
        - Correlation dosn't show causation/
        -The best performing Random Forest model reached a score of about 45.5% meaning that over half the popularity variation remains unexplained.
        - The models were evaluated using a certain train-test split, so results could differ with other datasets or splits.
        - The analysis focuses more on selected audio characteristics and doesn't account for every factor affecting the popularity of a song.
        """
    )

    st.divider()

    st.subheader("Overall Conclusion")

    st.markdown(
        """
        This analysis investigated relationships between Spotify popularity, music genres and audio characteristics.

        The results showed that popularity varies across genres and individual audio characteristics have different relationships with the popularity.
        The Random Forest model using audio features only performed best in predictive performance, with an R-squared score of 0.455/ 45.5%.

        However, the finsings showed that explaining and predicting music popularity isn't simple. Audio characteristics alone can't explain every factor affecting a song/tracks popularity.
        """
    )





    

    