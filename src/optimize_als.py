import json
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from scipy.sparse import csr_matrix
from implicit.als import AlternatingLeastSquares


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

N_TRIALS = 20
TOP_K = 10
SEARCH_SAMPLE_SIZE = 1000
TEST_SAMPLE_SIZE = 5000


def load_data():
    positive = pd.read_csv(DATA_DIR / "positive_ratings.csv")
    negative = pd.read_csv(DATA_DIR / "negative_ratings.csv")
    watched = pd.read_csv(DATA_DIR / "watched.csv")

    active_users = set(positive["user_id"].unique())

    negative = negative[negative["user_id"].isin(active_users)].copy()
    watched = watched[watched["user_id"].isin(active_users)].copy()

    return positive, negative, watched


# Подготовка обучающей матрицы и выборок для оценки
def prepare_data(positive, negative, watched):
    test = positive.groupby(
        "user_id", group_keys=False
    ).sample(n=1, random_state=42)

    train_positive = positive.drop(test.index).copy()

    eligible_anime = set(train_positive["anime_id"].unique())
    test = test[test["anime_id"].isin(eligible_anime)]

    test_sample = test.sample(
        n=min(TEST_SAMPLE_SIZE, len(test)),
        random_state=42
    )

    search_sample = test_sample.sample(
        n=min(SEARCH_SAMPLE_SIZE, len(test_sample)),
        random_state=123
    )

    all_users = sorted(positive["user_id"].unique())

    all_anime = sorted(
        set(positive["anime_id"])
        | set(negative["anime_id"])
        | set(watched["anime_id"])
    )

    user_to_idx = {user_id: idx for idx, user_id in enumerate(all_users)}
    anime_to_idx = {anime_id: idx for idx, anime_id in enumerate(all_anime)}

    train_positive["user_idx"] = train_positive["user_id"].map(user_to_idx)
    train_positive["anime_idx"] = train_positive["anime_id"].map(anime_to_idx)
    train_positive["weight"] = train_positive["rating"] - 7

    negative["user_idx"] = negative["user_id"].map(user_to_idx)
    negative["anime_idx"] = negative["anime_id"].map(anime_to_idx)
    negative["weight"] = -(5 - negative["rating"])

    events = pd.concat(
        [
            train_positive[["user_idx", "anime_idx", "weight"]],
            negative[["user_idx", "anime_idx", "weight"]]
        ],
        ignore_index=True
    )

    train_matrix = csr_matrix(
        (
            events["weight"].astype(np.float32),
            (events["user_idx"], events["anime_idx"])
        ),
        shape=(len(all_users), len(all_anime)),
        dtype=np.float32
    )

    eligible_items = np.array(
        [anime_to_idx[anime_id] for anime_id in eligible_anime],
        dtype=np.int32
    )

    train_positive_by_user = (
        train_positive.groupby("user_idx")["anime_idx"]
        .apply(set)
        .to_dict()
    )

    negative_by_user = (
        negative.groupby("user_idx")["anime_idx"]
        .apply(set)
        .to_dict()
    )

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

    test_sample = test_sample.copy()
    test_sample["user_idx"] = test_sample["user_id"].map(user_to_idx)
    test_sample["anime_idx"] = test_sample["anime_id"].map(anime_to_idx)

    search_sample = search_sample.copy()
    search_sample["user_idx"] = search_sample["user_id"].map(user_to_idx)
    search_sample["anime_idx"] = search_sample["anime_id"].map(anime_to_idx)

    return (
        train_matrix,
        eligible_items,
        train_positive_by_user,
        negative_by_user,
        watched_by_user,
        test_sample,
        search_sample,
        user_to_idx,
        anime_to_idx
    )


# Оценка качества рекомендаций
def evaluate(
    model,
    train_matrix,
    eligible_items,
    train_positive_by_user,
    negative_by_user,
    watched_by_user,
    test_data
):
    hits = 0
    evaluated_users = 0

    for row in test_data.itertuples():
        user_idx = int(row.user_idx)
        target_item = int(row.anime_idx)

        recommendations, _ = model.recommend(
            user_idx,
            train_matrix[user_idx],
            N=min(500, len(eligible_items)),
            filter_already_liked_items=False,
            items=eligible_items
        )

        excluded = (
            train_positive_by_user.get(user_idx, set())
            | negative_by_user.get(user_idx, set())
            | watched_by_user.get(user_idx, set())
        )

        recommendations = [
            item for item in recommendations
            if item not in excluded
        ][:TOP_K]

        if target_item in recommendations:
            hits += 1

        evaluated_users += 1

    return hits / evaluated_users if evaluated_users else 0.0


def main():
    # Загрузка и подготовка данных
    positive, negative, watched = load_data()

    (
        train_matrix,
        eligible_items,
        train_positive_by_user,
        negative_by_user,
        watched_by_user,
        test_sample,
        search_sample,
        user_to_idx,
        anime_to_idx
    ) = prepare_data(positive, negative, watched)

    # Настройка MLflow
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("Anime_Recommendation_ALS")

    with mlflow.start_run(run_name="ALS_Optuna_Optimization"):

        mlflow.log_param("n_trials", N_TRIALS)
        mlflow.log_param("search_sample_size", len(search_sample))
        mlflow.log_param("test_sample_size", len(test_sample))
        mlflow.log_param("model", "AlternatingLeastSquares")

        # Подбор гиперпараметров через Optuna
        def objective(trial):
            factors = trial.suggest_categorical(
                "factors", [32, 64, 96, 128]
            )

            regularization = trial.suggest_float(
                "regularization", 0.01, 0.5, log=True
            )

            iterations = trial.suggest_int(
                "iterations", 15, 40, step=5
            )

            model = AlternatingLeastSquares(
                factors=factors,
                regularization=regularization,
                iterations=iterations,
                random_state=42
            )

            model.fit(train_matrix, show_progress=False)

            recall = evaluate(
                model,
                train_matrix,
                eligible_items,
                train_positive_by_user,
                negative_by_user,
                watched_by_user,
                search_sample
            )

            print(
                f"Trial {trial.number + 1}/{N_TRIALS}: "
                f"Recall@10={recall:.4f}"
            )

            return recall

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        study.optimize(objective, n_trials=N_TRIALS)

        # Финальное обучение с лучшими параметрами
        best_params = study.best_params

        best_model = AlternatingLeastSquares(
            factors=best_params["factors"],
            regularization=best_params["regularization"],
            iterations=best_params["iterations"],
            random_state=42
        )

        best_model.fit(train_matrix, show_progress=False)

        final_recall = evaluate(
            best_model,
            train_matrix,
            eligible_items,
            train_positive_by_user,
            negative_by_user,
            watched_by_user,
            test_sample
        )

        print(f"Best search Recall@10: {study.best_value:.4f}")
        print(f"Final Recall@10: {final_recall:.4f}")

        # Сохранение модели и результатов
        model_path = MODELS_DIR / "als_model_v2_optuna.npz"
        mappings_path = MODELS_DIR / "mappings_optuna.pkl"
        params_path = MODELS_DIR / "optuna_best_params.json"
        trials_path = MODELS_DIR / "optuna_trials.csv"

        best_model.save(str(model_path))

        with open(mappings_path, "wb") as file:
            pickle.dump(
                {
                    "user_to_idx": user_to_idx,
                    "anime_to_idx": anime_to_idx
                },
                file
            )

        with open(params_path, "w") as file:
            json.dump(best_params, file, indent=4)

        study.trials_dataframe().to_csv(trials_path, index=False)

        # Логирование параметров, метрик и артефактов в MLflow
        mlflow.log_params(best_params)
        mlflow.log_metric("best_search_recall", study.best_value)
        mlflow.log_metric("final_recall", final_recall)

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(mappings_path))
        mlflow.log_artifact(str(params_path))
        mlflow.log_artifact(str(trials_path))

    print("Optimization completed. Results logged to MLflow.")


if __name__ == "__main__":
    main()
