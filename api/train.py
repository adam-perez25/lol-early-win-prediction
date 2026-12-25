"""Fit the final model on the training games and save it. Run: python -m api.train"""
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from api.model import FEATURES, MODEL_PATH, build_pipeline

DATA_PATH = MODEL_PATH.parents[1] / "data" / "lol_ranked_games.csv"


def drop_finished_rows(df):
    """Remove the rows recorded after their game had ended. gameDuration is in milliseconds."""
    return df[df["frame"] * 60_000 <= df["gameDuration"]]


def main():
    df = drop_finished_rows(pd.read_csv(DATA_PATH))
    X, y, groups = df[FEATURES], df["hasWon"], df["gameId"]

    # Same split by game as the notebook, so the test metrics are comparable
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train, test = next(splitter.split(X, y, groups))

    model = build_pipeline().fit(X.iloc[train], y.iloc[train])
    probability = model.predict_proba(X.iloc[test])[:, 1]
    print(f"Test ROC-AUC {roc_auc_score(y.iloc[test], probability):.3f}, "
          f"accuracy {accuracy_score(y.iloc[test], probability >= 0.5):.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Saved {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
