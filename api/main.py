"""Win probability API. Run: uvicorn api.main:app"""
from functools import lru_cache

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from api.model import FEATURES, MODEL_PATH, build_row

REQUIRED = ["goldDiff", "expDiff", "champLevelDiff", "kills", "deaths", "assists",
            "wardsPlaced", "wardsDestroyed", "wardsLost"]
SIGNED = {"goldDiff", "expDiff", "champLevelDiff"}
RELIABLE_MINUTES = range(18, 41)  # accuracy >= 80% on the test set
CLEAR_FAVOURITE = 0.8
# Upper bounds: the largest value in the data for either team, plus a small margin.
# Turrets and heralds get no margin, since the game has no more of them.
GOLD_LIMIT, EXP_LIMIT, LEVEL_LIMIT = 30_000, 50_000, 5  # either team can be ahead
MAXIMA = {"kills": 90, "deaths": 90, "assists": 170,
          "wardsPlaced": 1200, "wardsDestroyed": 140, "wardsLost": 140}
SIGNED = {"goldDiff": GOLD_LIMIT, "expDiff": EXP_LIMIT, "champLevelDiff": LEVEL_LIMIT}


def _upper_bound(name):
    if name in MAXIMA:
        return MAXIMA[name]
    if name.endswith("ElderDrake") or name.endswith("BaronNashor"):
        return 5
    if name.endswith("Drake"):
        return 4  # four of one element is the most a team can take
    if name.endswith("Inhibitor"):
        return 5  # inhibitors respawn
    if name.endswith("RiftHerald") or name.endswith("BotBaseTurret"):
        return 2
    return 1  # a lane turret


def _field(name):
    kind = float if name == "champLevelDiff" else int
    default = ... if name in REQUIRED else 0
    if name in SIGNED:
        limits = {"ge": -SIGNED[name], "le": SIGNED[name]}
    else:
        limits = {"ge": 0, "le": _upper_bound(name)}
    if kind is float:
        limits["allow_inf_nan"] = False
    return kind, Field(default, **limits)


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


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, error: RequestValidationError):
    """Say which field is wrong without sending the input back: NaN is not valid JSON."""
    detail = [{
        "type": e["type"],
        "loc": [p.encode(errors="replace").decode() if isinstance(p, str) else p for p in e["loc"]],
        "msg": e["msg"],
    } for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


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
