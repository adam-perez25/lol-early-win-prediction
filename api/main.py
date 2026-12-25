"""Win probability API. Run: uvicorn api.main:app"""
from functools import lru_cache

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, create_model

from api.model import FEATURES, MODEL_PATH, build_row

REQUIRED = ["goldDiff", "expDiff", "champLevelDiff", "kills", "deaths", "assists",
            "wardsPlaced", "wardsDestroyed", "wardsLost"]
SIGNED = {"goldDiff", "expDiff", "champLevelDiff"}
RELIABLE_MINUTES = range(20, 33)  # accuracy >= 80% on the test set
CLEAR_FAVOURITE = 0.8
LIMIT = 1_000_000  # far above any real game, keeps absurd numbers out


def _field(name):
    kind = float if name == "champLevelDiff" else int
    default = ... if name in REQUIRED else 0
    limits = {"ge": -LIMIT if name in SIGNED else 0, "le": LIMIT}
    return kind, Field(default, allow_inf_nan=False, **limits) if kind is float else Field(default, **limits)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# One field per model attribute. isFirstTower is derived from the turrets.
GameState = create_model(
    "GameState",
    __base__=_Strict,
    frame=(int, Field(..., ge=10, le=56, description="Game minute")),
    **{name: _field(name) for name in FEATURES if name not in ("frame", "isFirstTower")},
)


class Prediction(BaseModel):
    blue_win_probability: float
    red_win_probability: float
    predicted_winner: str
    clear_favourite: bool
    reliable_minute: bool


@lru_cache(maxsize=1)
def _read_model():
    return joblib.load(MODEL_PATH)


def load_model():
    """The trained model, or None if it has not been trained yet."""
    return _read_model() if MODEL_PATH.exists() else None


app = FastAPI(title="LoL win probability", description="Blue team win probability for a Platinum solo queue game.")


def require_model():
    model = load_model()
    if model is None:
        raise HTTPException(503, "No trained model. Run: python -m api.train")
    return model


@app.get("/health")
def health():
    require_model()
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(state: GameState):
    blue = float(require_model().predict_proba(build_row(state.model_dump()))[0, 1])
    return Prediction(
        blue_win_probability=blue,
        red_win_probability=1 - blue,
        predicted_winner="blue" if blue >= 0.5 else "red",
        clear_favourite=max(blue, 1 - blue) >= CLEAR_FAVOURITE,
        reliable_minute=state.frame in RELIABLE_MINUTES,
    )
