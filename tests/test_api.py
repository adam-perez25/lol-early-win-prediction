import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main
from api.model import FEATURES, build_row
from api.train import drop_finished_rows

EVEN_GAME = {
    "frame": 20, "goldDiff": 0, "expDiff": 0, "champLevelDiff": 0,
    "kills": 10, "deaths": 10, "assists": 12,
    "wardsPlaced": 40, "wardsDestroyed": 5, "wardsLost": 5,
}


@pytest.fixture
def client():
    if main.load_model() is None:
        pytest.skip("no trained model: run python -m api.train")
    return TestClient(main.app)


def predict(client, **changes):
    response = client.post("/predict", json={**EVEN_GAME, **changes})
    assert response.status_code == 200, response.text
    return response.json()


def test_row_has_every_model_feature_and_derives_first_tower():
    row = build_row({**EVEN_GAME, "destroyedMidOuterTurret": 1})
    assert list(row.columns) == FEATURES
    assert row.loc[0, "isFirstTower"] == 1
    assert row.loc[0, "killedFireDrake"] == 0
    assert build_row(EVEN_GAME).loc[0, "isFirstTower"] == 0


def test_probabilities_add_up_and_follow_the_gold(client):
    ahead = predict(client, goldDiff=8000, expDiff=6000, champLevelDiff=1.4)
    behind = predict(client, goldDiff=-8000, expDiff=-6000, champLevelDiff=-1.4)
    assert ahead["blue_win_probability"] + ahead["red_win_probability"] == pytest.approx(1)
    assert ahead["predicted_winner"] == "blue" and ahead["clear_favourite"]
    assert behind["predicted_winner"] == "red" and behind["clear_favourite"]


def test_reliable_minute_is_20_to_32(client):
    flags = [predict(client, frame=m)["reliable_minute"] for m in (18, 20, 32, 34)]
    assert flags == [False, True, True, False]


@pytest.mark.parametrize("changes", [{"frame": 8}, {"kills": -1}, {"goldDif": 100}, {"goldDiff": 10**30}])
def test_bad_input_is_rejected(client, changes):
    assert client.post("/predict", json={**EVEN_GAME, **changes}).status_code == 422


def test_missing_model_answers_503(monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: None)
    client = TestClient(main.app)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=EVEN_GAME).status_code == 503


def test_rows_after_the_end_of_the_game_are_dropped():
    rows = pd.DataFrame({"frame": [10, 12, 14], "gameDuration": [720_000] * 3})
    assert list(drop_finished_rows(rows)["frame"]) == [10, 12]
