"""
Build Recoflix recommendation artifacts.

Run:
    python reco_model.py

Datasets are joined by TMDB IDs, not titles. The script stores only the
nearest 9 movie indices per movie instead of a 4,803 x 4,803 dense matrix.
This keeps generated artifacts small enough for a normal GitHub repository.
"""
from pathlib import Path
import ast
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
MOVIES_CSV = BASE_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = BASE_DIR / "tmdb_5000_credits.csv"


def parse_json_names(value):
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
        return [item.get("name", "") for item in parsed if isinstance(item, dict) and item.get("name")]
    except (ValueError, SyntaxError, TypeError):
        return []


def parse_cast(value, limit=3):
    return parse_json_names(value)[:limit]


def parse_director(value):
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
        return [
            item.get("name", "")
            for item in parsed
            if isinstance(item, dict)
            and item.get("job") == "Director"
            and item.get("name")
        ]
    except (ValueError, SyntaxError, TypeError):
        return []


def main():
    if not MOVIES_CSV.exists() or not CREDITS_CSV.exists():
        raise FileNotFoundError(
            "Place tmdb_5000_movies.csv and tmdb_5000_credits.csv beside reco_model.py."
        )

    movie_source = pd.read_csv(MOVIES_CSV)
    credit_source = pd.read_csv(CREDITS_CSV)

    if movie_source["id"].duplicated().any() or credit_source["movie_id"].duplicated().any():
        raise ValueError("Duplicate movie IDs found; inspect the source datasets.")

    credit_features = credit_source[["movie_id", "cast", "crew"]]
    merged = movie_source.merge(
        credit_features,
        left_on="id",
        right_on="movie_id",
        how="inner",
        validate="one_to_one",
    )

    required = ["id", "title", "genres", "keywords", "cast", "crew", "vote_average"]
    missing = [column for column in required if column not in merged.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = merged[required].copy()
    data["genres"] = data["genres"].apply(parse_json_names)
    data["keywords"] = data["keywords"].apply(parse_json_names)
    data["cast"] = data["cast"].apply(parse_cast)
    data["crew"] = data["crew"].apply(parse_director)
    data["tags"] = (
        data["genres"] + data["keywords"] + data["cast"] + data["crew"]
    ).apply(lambda parts: " ".join(str(part) for part in parts if part))
    data = data.reset_index(drop=True)

    vectorizer = CountVectorizer(max_features=8000, stop_words="english")
    vectors = vectorizer.fit_transform(data["tags"])

    # Keep only each movie's 9 nearest neighbours. This avoids saving a huge
    # dense similarity matrix while preserving the app's recommendation logic.
    top_k = min(9, max(0, len(data) - 1))
    nearest = np.empty((len(data), top_k), dtype=np.int32)
    batch_size = 64

    for start in range(0, len(data), batch_size):
        end = min(start + batch_size, len(data))
        scores = cosine_similarity(vectors[start:end], vectors)
        for local_row, global_row in enumerate(range(start, end)):
            scores[local_row, global_row] = -1.0
            candidates = np.argpartition(scores[local_row], -top_k)[-top_k:]
            candidates = candidates[np.argsort(scores[local_row, candidates])[::-1]]
            nearest[global_row] = candidates

    with (BASE_DIR / "movies.pkl").open("wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    with (BASE_DIR / "recommendations.pkl").open("wb") as file:
        pickle.dump(nearest, file, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Training complete: {len(data):,} movies")
    print(f"Top-{top_k} recommendations stored for every movie")
    print("Saved movies.pkl and recommendations.pkl")


if __name__ == "__main__":
    main()
