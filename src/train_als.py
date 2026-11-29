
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

ratings = pd.read_csv(DATA / "positive_ratings.csv")

user_ids = ratings["user_id"].unique()
anime_ids = ratings["anime_id"].unique()

user_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
anime_to_idx = {aid: idx for idx, aid in enumerate(anime_ids)}

ratings["user_idx"] = ratings["user_id"].map(user_to_idx)
ratings["anime_idx"] = ratings["anime_id"].map(anime_to_idx)

n_users = len(user_to_idx)
n_anime = len(anime_to_idx)

print("Пользователей:", n_users)
print("Аниме:", n_anime)

rng = np.random.default_rng(42)

test_indices = []

for _, group in ratings.groupby("user_idx").indices.items():
    test_indices.append(rng.choice(group))

test_indices = np.array(test_indices)

is_test = np.zeros(len(ratings), dtype=bool)
is_test[test_indices] = True

train = ratings.loc[~is_test].copy()
test = ratings.loc[is_test].copy()

print("Обучающих взаимодействий:", len(train))
print("Тестовых взаимодействий:", len(test))

train_confidence = train["rating"].to_numpy() - 7

user_items = csr_matrix(
    (
        train_confidence,
        (
            train["user_idx"].to_numpy(),
            train["anime_idx"].to_numpy()
        )
    ),
    shape=(n_users, n_anime),
    dtype=np.float32
)

model = AlternatingLeastSquares(
    factors=32,
    regularization=0.1,
    iterations=20,
    random_state=42
)

print("\nНачинаем обучение ALS...")
model.fit(user_items, show_progress=True)

print("Обучение завершено!")

test_sample = test.sample(
    n=min(5000, len(test)),
    random_state=42
)

hits = 0
precision_sum = 0
evaluated_users = 0

for row in test_sample.itertuples():
    user_idx = int(row.user_idx)
    true_anime_idx = int(row.anime_idx)

    recommended_ids, scores = model.recommend(
        user_idx,
        user_items[user_idx],
        N=10,
        filter_already_liked_items=True
    )

    if true_anime_idx in recommended_ids:
        hits += 1
        precision_sum += 1 / 10

    evaluated_users += 1

recall_at_10 = hits / evaluated_users
precision_at_10 = precision_sum / evaluated_users

print("\nРезультаты:")
print(f"Recall@10: {recall_at_10:.4f}")
print(f"Precision@10: {precision_at_10:.4f}")

model.save(str(MODELS / "als_model.npz"))

with open(MODELS / "mappings.pkl", "wb") as file:
    pickle.dump(
        {
            "user_to_idx": user_to_idx,
            "anime_to_idx": anime_to_idx,
            "idx_to_user": {v: k for k, v in user_to_idx.items()},
            "idx_to_anime": {v: k for k, v in anime_to_idx.items()},
        },
        file
    )

print("\nМодель и mappings сохранены в папке models/")
