
import pandas as pd
from pathlib import Path

# Определяем корень проекта
ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

PROCESSED.mkdir(parents=True, exist_ok=True)

# Загружаем данные
anime = pd.read_csv(RAW / "anime.csv")
ratings = pd.read_csv(RAW / "rating.csv")

print("Исходное количество оценок:", len(ratings))

# Удаляем дубликаты взаимодействий
ratings = ratings.drop_duplicates(
    subset=["user_id", "anime_id"],
    keep="last"
)

positive = ratings[ratings["rating"].between(8, 10)].copy()

negative = ratings[ratings["rating"].between(1, 4)].copy()

watched = ratings[ratings["rating"] == -1].copy()

user_counts = positive.groupby("user_id").size()
active_users = user_counts[user_counts >= 5].index

positive = positive[positive["user_id"].isin(active_users)]

anime_ids = set(anime["anime_id"])

positive = positive[positive["anime_id"].isin(anime_ids)]
negative = negative[negative["anime_id"].isin(anime_ids)]
watched = watched[watched["anime_id"].isin(anime_ids)]

positive.to_csv(PROCESSED / "positive_ratings.csv", index=False)
negative.to_csv(PROCESSED / "negative_ratings.csv", index=False)
watched.to_csv(PROCESSED / "watched.csv", index=False)
anime.to_csv(PROCESSED / "anime.csv", index=False)

print("\nПодготовка завершена!")
print("Положительные оценки:", len(positive))
print("Отрицательные оценки:", len(negative))
print("Просмотрено без оценки:", len(watched))
print("Активные пользователи:", positive["user_id"].nunique())
print("Аниме в каталоге:", len(anime))

print("\nФайлы сохранены:", PROCESSED)
