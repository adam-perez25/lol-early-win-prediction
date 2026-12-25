# When can we predict the winner of a League of Legends game? (solo queue)

*[Versió en català](README.ca.md)*

This project compares machine learning models that predict the winner of a League of Legends game from in-game statistics (gold, experience, deaths and objectives) recorded every two minutes, from minute 10 to the end of the game. I wanted to see how the prediction improves as a game goes on, and from which minute the result can be predicted reliably.

## Data

I used [League of Legends SOLO-Q Ranked Games](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games), published under the CC0 license.

It has about 25,000 ranked solo queue games at Platinum level. There is one row per game and moment in time, for a total of 242,572 rows and 59 columns.

In 41% of the games the last row is later than `gameDuration`, so it describes a game that is already over. I drop those rows before splitting the data, which leaves 232,274 rows from 24,891 games.

- Target: `hasWon`, whether the blue team won
- Task: binary classification
- Frequency: one observation every 2 minutes

The data is not included in the repository because of its size. Download it from Kaggle and save it as `data/lol_ranked_games.csv`.

## Approach

Each game appears in several rows, one per recorded moment, so I split the data by `gameId`. All the rows of a game stay in the same set, and no game appears in both train and test (data leakage).

- 80% of the games for training
- 20% of the games for testing
- 5-fold cross-validation inside the training 80%, keeping the share of wins in each fold

All splits are made by game with `StratifiedGroupKFold`.

I left out `gameDuration` as an attribute because it is only known when the game ends (I only use it for the filter above). I also dropped the four constant columns and `isFirstBlood`, which carries the same information as `kills > 0`.

All preprocessing (scaling, interaction attributes and attribute selection) is fitted on training data only, inside scikit-learn pipelines.

### Models compared

Logistic regression, KNN, Random Forest and HistGradientBoosting, against two baselines: the majority class, and "the team with more gold wins". Each model was tuned with `GridSearchCV`.

The main metric is ROC-AUC. I also report accuracy, which is valid here because the classes are balanced.

Before training, I fixed the selection rule: take the model with the best mean ROC-AUC, unless a simpler one is within one standard deviation of it.

## Results

### Model comparison (cross-validation)

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Baseline: majority class | 0.500 | 50.2% |
| Baseline: more gold wins | 0.856 ± 0.003 | 77.4% |
| **Logistic regression** | **0.874 ± 0.005** | **78.6%** |
| HistGradientBoosting | 0.873 ± 0.005 | 78.6% |
| Random Forest | 0.871 ± 0.005 | 78.5% |
| KNN | 0.862 ± 0.004 | 77.8% |

The chance of winning follows an S-shaped curve against the gold lead, which is the shape logistic regression fits. The interaction attributes cover the fact that gold weighs differently depending on the minute. This is why the tree-based models do not improve on it.

Logistic regression has the best mean ROC-AUC, beats the other models in all 5 folds and is simpler than the tree-based ones.

The final model is logistic regression with C = 1 and the interaction attributes gold × minute and experience × minute.

### Final evaluation

After choosing the model, I evaluated it once on the 4,978 games of the test set:

| Model | ROC-AUC (95% CI) | Accuracy (95% CI) |
|---|---|---|
| **Logistic regression** | **0.873** (0.865 to 0.880) | **78.8%** (78.0 to 79.6%) |
| Baseline: more gold wins | 0.852 (0.842 to 0.861) | 76.9% (75.9 to 77.8%) |

The confidence intervals come from a bootstrap by game. The test results match the cross-validation ones.

The model is well calibrated, with a Brier score of 0.145. When it says a team has a 75% chance of winning, that team wins about three times out of four.

## From which minute is the prediction reliable?

Before looking at the test set, I defined a minute as reliable when the accuracy over the games still being played was at least 80%.

| Model | First reliable minute | Reliable until minute |
|---|---|---|
| **Logistic regression** | **20** (close to the threshold, safer from 22) | 32 |
| Baseline: more gold wins | 22 | 26 |

On the test set, logistic regression gets there about two minutes before the gold rule and stays reliable six minutes longer. Late in the game only the even matches are still being played, and after minute 32 the model drops below 80% too.

Cross-validation does not clearly show the earlier start. There the model reaches 80% at minute 20 and the gold rule at minute 22, but at minute 20 the gold rule is already at 79.9%.

- When the model gives a team 80% or more, it is right more than 90% of the time at every minute up to 36. At minute 38 it is 89%, and later there are too few games to tell.
- At minute 10 this happens in about one game in four.
- At minute 26 it happens in almost two in three.
- Errors concentrate in even games: with less than 1,000 gold of difference the model is right 62% of the time, and with more than 7,000 it is right 96% of the time.

## Use case

The model could show the live win probability while a Platinum game is being streamed, updated every 2 minutes from minute 10. Because it is well calibrated, the percentage can be shown as it comes out.

## API

The final model is also available as a small web API (FastAPI). It needs Python 3.12 or newer. With the dataset in `data/`:

```bash
pip install -r api/requirements.txt
python -m api.train          # fits the model, prints the test metrics and saves api/model.joblib
uvicorn api.main:app
```

Send the state of a game to `POST /predict`. Objectives you leave out (drakes, turrets and so on) count as none taken.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"frame": 20, "goldDiff": 2500, "expDiff": 1800, "champLevelDiff": 0.4, "kills": 14, "deaths": 10, "assists": 18, "wardsPlaced": 45, "wardsDestroyed": 6, "wardsLost": 5, "destroyedMidOuterTurret": 1}'
```

The answer has the win probability of each team, the predicted winner, `clear_favourite` (one team has 80% or more) and `reliable_minute` (minutes 20 to 32). The interactive documentation is at `http://127.0.0.1:8000/docs`.

Run the tests with `pytest`.

## Limitations

Comebacks cannot be foreseen from the state of the game at that moment. The data only covers Platinum games and has no information about champions or team compositions.

Read the results as performance on this kind of game, not as a general conclusion for every level and game mode.

## Reproducing the project

Random processes use a fixed seed.

```text
lol-early-win-prediction/
├── api/           # web API for the final model
├── data/          # dataset, not included
├── figures/       # presentation figures
├── notebooks/
│   ├── lol_winner_prediction_en.ipynb   # English, exploration and models
│   ├── 01_exploracio.ipynb              # Catalan, exploration
│   └── 02_models_i_resultats.ipynb      # Catalan, models and results
├── tests/         # API tests
├── README.md
├── README.ca.md
└── requirements.txt
```

1. Download `lol_ranked_games.csv` from the [Kaggle page](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games).
2. Save it in `data/`.
3. With Python 3.12 or newer, install the dependencies in `requirements.txt`.
4. Run `notebooks/lol_winner_prediction_en.ipynb` (or the two Catalan notebooks in order).

Run time depends on the machine. The KNN and Random Forest hyperparameter searches take the longest.

## Author

- Adam Perez (GitHub: [adam-perez25](https://github.com/adam-perez25))

## AI use statement

I used **Claude** by Anthropic as an assistant during the project:

- to write a first draft of the code and the text;
- to review the results and check claims about the data.

I reviewed and modified every draft, made the project decisions and checked that the conclusions agree with the data. When a claim did not add up, I questioned it and tested it against the data, for example when I investigated what `isFirstBlood` and `isFirstTower` really mean.
