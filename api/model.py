"""The final model of the notebook: logistic regression with two interaction attributes."""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MODEL_PATH = Path(__file__).with_name("model.joblib")

TEAMS = ("destroyed", "lost")
LANES = ("Top", "Mid", "Bot")

# Same columns, in the same order, as the training data
FEATURES = (
    ["frame", "goldDiff", "expDiff", "champLevelDiff", "isFirstTower"]
    + [f"{who}{kind}Drake" for who in ("killed", "lost") for kind in ("Fire", "Water", "Air", "Earth", "Elder")]
    + ["killedBaronNashor", "lostBaronNashor", "killedRiftHerald", "lostRiftHerald"]
    + [f"{who}{lane}Inhibitor" for who in TEAMS for lane in LANES]
    + [f"{who}{lane}NexusTurret" for who in TEAMS for lane in LANES]
    + ["destroyedBotBaseTurret", "lostBotBaseTurret"]
    + [f"{who}{lane}{tier}Turret" for tier in ("Inner", "Outer") for who in TEAMS for lane in LANES]
    + ["kills", "deaths", "assists", "wardsPlaced", "wardsDestroyed", "wardsLost"]
)


def add_interactions(X):
    X = X.copy()
    X["goldDiff_x_frame"] = X["goldDiff"] * X["frame"]
    X["expDiff_x_frame"] = X["expDiff"] * X["frame"]
    return X


def build_pipeline():
    return Pipeline([
        ("interactions", FunctionTransformer(add_interactions)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=1, max_iter=3000)),
    ])


def build_row(state):
    """One game state as a model input. Objectives not given count as none taken."""
    values = {name: state.get(name, 0) for name in FEATURES}
    values["isFirstTower"] = int(any(
        values[name] > 0 for name in FEATURES if name.startswith("destroyed") and name.endswith("Turret")
    ))
    return pd.DataFrame([values], columns=FEATURES)
