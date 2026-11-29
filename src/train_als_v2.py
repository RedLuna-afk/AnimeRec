import pickle
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

MODELS.mkdir(parents=True, exist_ok=True)

positive = pd.read_csv(DATA / "positive_ratings.csv")
negative = pd.read_csv(DATA / "negative_ratings.csv")
watched = pd.read_csv(DATA / "watched.csv")

active_users = set(positive["user_id"].unique())
negative = negative[negative["user_id"].isin(active_users)].copy()

user_ids = positive["user_id"].unique()

anime_ids = pd.concat([
    positive["anime_id"],
    negative["anime_id"]
]).unique()

user_to_idx = {
    uid: idx for idx, uid in enumerate(user_ids)
}

anime_to_idx = {
    aid: idx for idx, aid in enumerate(anime_ids)
}

positive["user_idx"] = positive["user_id"].map(user_to_idx)
positive["anime_idx"] = positive["anime_id"].map(anime_to_idx)

negative["user_idx"] = negative["user_id"].map(user_to_idx)
negative["anime_idx"] = negative["anime_id"].map(anime_to_idx)

n_users = len(user_to_idx)
n_anime = len(anime_to_idx)

print("Пользователей:", n_users)
print("Аниме:", n_anime)
print("Положительных оценок:", len(positive))
print("Отрицательных оценок:", len(negative))

rng = np.random.default_rng(42)

test_indices = []

for _, group in positive.groupby("user_idx").indices.items():
    test_indices.append(rng.choice(group))

test_indices = np.array(test_indices)

is_test = np.zeros(len(positive), dtype=bool)
is_test[test_indices] = True

train_positive = positive.loc[~is_test].copy()
test = positive.loc[is_test].copy()

train_positive["weight"] = (
    train_positive["rating"] - 7
).astype(np.float32)

negative["weight"] = (
    -(5 - negative["rating"])
).astype(np.float32)

train_events = pd.concat([
    train_positive[["user_idx", "anime_idx", "weight"]],
    negative[["user_idx", "anime_idx", "weight"]]
], ignore_index=True)

user_items = csr_matrix(
    (
        train_events["weight"].to_numpy(dtype=np.float32),
        (
            train_events["user_idx"].to_numpy(dtype=np.int32),
            train_events["anime_idx"].to_numpy(dtype=np.int32)
        )
    ),
    shape=(n_users, n_anime),
    dtype=np.float32
)

print("\nМатрица:", user_items.shape)
print("Взаимодействий в обучении:", user_items.nnz)

model = AlternatingLeastSquares(
    factors=32,
    regularization=0.1,
    iterations=20,
    random_state=42
)

print("\nНачинаем обучение ALS V2...")
model.fit(user_items, show_progress=True)

print("Обучение завершено!")

watched_by_user = (
    watched.groupby("user_id")["anime_id"]
    .apply(set)
    .to_dict()
)

test_sample = test.sample(
    n=min(5000, len(test)),
    random_state=42
)

hits = 0
precision_sum = 0.0
ndcg_sum = 0.0
evaluated_users = 0

for row in test_sample.itertuples():

    user_idx = int(row.user_idx)
    true_anime_idx = int(row.anime_idx)
    user_id = row.user_id

    recommended_ids, scores = model.recommend(
        user_idx,
        user_items[user_idx],
        N=min(500, n_anime),
        filter_already_liked_items=True
    )

    watched_ids = watched_by_user.get(user_id, set())

    filtered_recommendations = [
        int(item_idx)
        for item_idx in recommended_ids
        if anime_ids[int(item_idx)] not in watched_ids
    ][:10]

    if true_anime_idx in filtered_recommendations:
        hits += 1

        rank = filtered_recommendations.index(true_anime_idx) + 1

        precision_sum += 1 / 10
        ndcg_sum += 1 / np.log2(rank + 1)

    evaluated_users += 1

recall_at_10 = hits / evaluated_users
precision_at_10 = precision_sum / evaluated_users
ndcg_at_10 = ndcg_sum / evaluated_users

print("\nРезультаты ALS V2:")
print(f"Recall@10:    {recall_at_10:.4f}")
print(f"Precision@10: {precision_at_10:.4f}")
print(f"NDCG@10:      {ndcg_at_10:.4f}")

model.save(str(MODELS / "als_model_v2.npz"))

with open(MODELS / "mappings_v2.pkl", "wb") as file:
    pickle.dump(
        {
            "user_to_idx": user_to_idx,
            "anime_to_idx": anime_to_idx,
            "idx_to_user": {
                v: k for k, v in user_to_idx.items()
            },
            "idx_to_anime": {
                v: k for k, v in anime_to_idx.items()
            }
        },
        file
    )

print("\nALS V2 и mappings сохранены!")
