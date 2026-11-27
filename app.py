
from pathlib import Path
import os
import os
import pickle

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
TMDB_API_URL = "https://api.themoviedb.org/3/movie/"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w500"

# Avoid fetching the same movie poster repeatedly.
poster_cache = {}


def get_movie_poster(movie_id):
    movie_id = int(movie_id)

    if movie_id in poster_cache:
        return poster_cache[movie_id]

    if not TMDB_API_KEY:
        app.logger.error("TMDB API key is missing.")
        return None

    try:
        response = requests.get(
            f"{TMDB_API_URL}{movie_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=8,
        )
        response.raise_for_status()

        poster_path = response.json().get("poster_path")
        poster_url = (
            f"{TMDB_IMAGE_URL}{poster_path}"
            if poster_path else None
        )

        poster_cache[movie_id] = poster_url
        return poster_url

    except requests.RequestException:
        app.logger.exception(
            "TMDB poster request failed for movie ID %s", movie_id
        )
        poster_cache[movie_id] = None
        return None


def movie_card(movie):
    return {
        "id": int(movie["id"]),
        "title": str(movie["title"]),
        "rating": round(float(movie["vote_average"]), 1),
        "poster": get_movie_poster(movie["id"]),
    }


def load_artifacts():
    movies_path = BASE_DIR / "movies.pkl"
    recommendations_path = BASE_DIR / "recommendations.pkl"

    if not movies_path.exists() or not recommendations_path.exists():
        raise FileNotFoundError(
            "Model files are missing. Run python reco_model.py first."
        )

    with movies_path.open("rb") as file:
        movie_data = pickle.load(file)

    with recommendations_path.open("rb") as file:
        recommendation_indices = pickle.load(file)

    if len(movie_data) != recommendation_indices.shape[0]:
        raise ValueError(
            "Model files are inconsistent. Run reco_model.py again."
        )

    if "id" not in movie_data.columns:
        raise ValueError(
            "Movie IDs missing. Run python reco_model.py again."
        )

    return movie_data, recommendation_indices


movies, recommendation_indices = load_artifacts()


def recommend(movie):
    query = (movie or "").strip().casefold()

    if not query:
        return None, []

    title_values = movies["title"].astype(str).str.casefold()
    matches = movies.index[title_values == query].tolist()

    if not matches:
        partial = movies.index[
            title_values.str.contains(query, regex=False)
        ].tolist()

        if len(partial) != 1:
            return None, []

        index = partial[0]
    else:
        index = matches[0]

    selected_movie = movie_card(movies.iloc[index])
    indices = recommendation_indices[index].tolist()

    recommendations = [
        movie_card(movies.iloc[idx]) for idx in indices
    ]

    return selected_movie, recommendations


def recommend_by_category(*selected_genres):
    selected = {
        genre.strip()
        for genre in selected_genres
        if genre and genre.strip()
    }

    if "Sci-Fi" in selected:
        selected.remove("Sci-Fi")
        selected.add("Science Fiction")

    if not selected:
        return []

    def has_selected_genre(genres):
        if not isinstance(genres, (list, tuple, set)):
            return False
        return bool(selected.intersection(genres))

    filtered = movies[movies["genres"].apply(has_selected_genre)]

    if filtered.empty:
        return []

    sample = filtered.sample(
        n=min(20, len(filtered)),
        random_state=42,
    )

    return [
        movie_card(row)
        for _, row in sample.iterrows()
    ]


@app.route("/")
def home():
    return render_template("index.html", error=None)


@app.route("/suggest", methods=["POST"])
def suggest():
    try:
        genres = [
            request.form.get("genre1", ""),
            request.form.get("genre2", ""),
            request.form.get("genre3", ""),
        ]

        recommendations = recommend_by_category(*genres)

        if not recommendations:
            return render_template(
                "index.html",
                error="Select at least one genre with available movies.",
            )

        return render_template(
            "index.html",
            error=None,
            top5=recommendations[:5],
            others=recommendations[5:],
        )

    except Exception:
        app.logger.exception("Category recommendation failed")
        return render_template(
            "index.html",
            error="Could not generate category recommendations.",
        ), 500


@app.route("/recommend", methods=["POST"])
def recommend_movies():
    try:
        movie = request.form.get("movie", "")
        selected, recommendations = recommend(movie)

        if selected is None:
            return render_template(
                "index.html",
                error=(
                    "Movie not found or title is ambiguous. "
                    "Enter the complete movie title."
                ),
            )

        return render_template(
            "index.html",
            error=None,
            selected=selected,
            top3=recommendations[:3],
            others=recommendations[3:],
        )

    except Exception:
        app.logger.exception("Movie recommendation failed")
        return render_template(
            "index.html",
            error="Could not generate recommendations.",
        ), 500


if __name__ == "__main__":
    app.run(debug=False)
