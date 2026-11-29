import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from prometheus_fastapi_instrumentator import Instrumentator

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

app = FastAPI(title="Anime Recommendation API")

Instrumentator().instrument(app).expose(app)

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "api" / "static"),
    name="static"
)

templates = Jinja2Templates(
    directory=ROOT / "api" / "templates"
)

# Загрузка модели и mappings
model = AlternatingLeastSquares()
model = model.load(
    str(MODELS_DIR / "als_model_v2_optuna.npz")
)

with open(MODELS_DIR / "mappings_optuna.pkl", "rb") as file:
    mappings = pickle.load(file)

user_to_idx = mappings["user_to_idx"]
anime_to_idx = mappings["anime_to_idx"]
idx_to_anime = {idx: anime_id for anime_id, idx in anime_to_idx.items()}

## Загрузка истории взаимодействий
positive = pd.read_csv(DATA_DIR / "positive_ratings.csv")
negative = pd.read_csv(DATA_DIR / "negative_ratings.csv")
watched = pd.read_csv(DATA_DIR / "watched.csv")

negative = negative[
    negative["user_id"].isin(user_to_idx)
].copy()

positive["user_idx"] = positive["user_id"].map(user_to_idx)
positive["anime_idx"] = positive["anime_id"].map(anime_to_idx)
positive["weight"] = positive["rating"] - 7

negative["user_idx"] = negative["user_id"].map(user_to_idx)
negative["anime_idx"] = negative["anime_id"].map(anime_to_idx)
negative["weight"] = -(5 - negative["rating"])

events = pd.concat(
    [
        positive[["user_idx", "anime_idx", "weight"]],
        negative[["user_idx", "anime_idx", "weight"]]
    ],
    ignore_index=True
).dropna()

interaction_matrix = csr_matrix(
    (
        events["weight"].astype("float32"),
        (
            events["user_idx"].astype(int),
            events["anime_idx"].astype(int)
        )
    ),
    shape=(len(user_to_idx), len(anime_to_idx)),
    dtype="float32"
)

# История просмотренного для всех пользователей
watched["anime_idx"] = watched["anime_id"].map(anime_to_idx)

watched = watched.dropna(subset=["anime_idx"]).copy()

watched_by_user_id = (
    watched.groupby("user_id")["anime_idx"]
    .apply(lambda x: set(x.astype(int)))
    .to_dict()
)

watched_by_user = {
    user_to_idx[user_id]: items
    for user_id, items in watched_by_user_id.items()
    if user_id in user_to_idx
}

# ID просмотренного аниме для каждого пользователя
watched_by_user = (
    watched.assign(
        user_idx=watched["user_id"].map(user_to_idx),
        anime_idx=watched["anime_id"].map(anime_to_idx)
    )
    .dropna(subset=["user_idx", "anime_idx"])
    .groupby("user_idx")["anime_idx"]
    .apply(lambda x: set(x.astype(int)))
    .to_dict()
)

anime = pd.read_csv(ROOT / "data" / "raw" / "anime.csv")
anime["anime_id"] = pd.to_numeric(anime["anime_id"], errors="coerce")
anime = anime.dropna(subset=["anime_id"])
anime["anime_id"] = anime["anime_id"].astype(int)
anime = anime.set_index("anime_id")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/recommend/{user_id}")
def recommend(user_id: int, n: int = 10):
    if n < 1 or n > 50:
        raise HTTPException(
            status_code=400,
            detail="n must be between 1 and 50"
        )

    if user_id in user_to_idx:
        user_idx = user_to_idx[user_id]

        recommendations, scores = model.recommend(
            user_idx,
            interaction_matrix[user_idx],
            N=min(1000, len(anime_to_idx)),
            filter_already_liked_items=False
        )

        excluded = (
            set(interaction_matrix[user_idx].indices)
            | watched_by_user.get(user_idx, set())
        )

        recommendation_type = "als"

    else:
        watched_items = watched_by_user_id.get(user_id, set())

        if not watched_items:
            raise HTTPException(
                status_code=404,
                detail="User not found or no watch history"
            )

        indices = sorted(watched_items)

        user_items = csr_matrix(
            (
                [1.0] * len(indices),
                ([0] * len(indices), indices)
            ),
            shape=(1, len(anime_to_idx)),
            dtype="float32"
        )

        recommendations, scores = model.recommend(
            0,
            user_items,
            N=min(1000, len(anime_to_idx)),
            filter_already_liked_items=False,
            recalculate_user=True
        )

        excluded = watched_items
        recommendation_type = "watch_history"

    results = []

    for item_idx, score in zip(recommendations, scores):
        if item_idx in excluded:
            continue

        anime_id = idx_to_anime[item_idx]

        if anime_id not in anime.index:
            continue

        item = anime.loc[anime_id]

        results.append({
            "anime_id": int(anime_id),
            "name": item["name"],
            "genre": item["genre"],
            "score": round(float(score), 4)
        })

        if len(results) == n:
            break

    return {
        "user_id": user_id,
        "recommendation_type": recommendation_type,
        "recommendations": results
    }

@app.get("/", response_class=HTMLResponse)
def home(request: Request, user_id: int = 5):
    response = recommend(user_id, 10)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "user_id": user_id,
            "recommendations": response["recommendations"]
        }
    )