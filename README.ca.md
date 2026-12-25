# Quan podem predir el guanyador a League of Legends (solo queue)

**Com de d'hora podem predir quin equip guanyarà una partida rankejada?**

Aquest projecte compara models d'aprenentatge computacional que intenten predir el guanyador d'una partida de League of Legends a partir de les estadístiques de joc (or, experiència, morts i objectius) registrades cada dos minuts, des del minut 10 fins al final de la partida.

L'objectiu és mesurar com millora la predicció a mesura que avança la partida i trobar el primer moment en què el resultat es pot predir de manera fiable.

## Base de dades

He fet servir el conjunt de dades [League of Legends SOLO-Q Ranked Games](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games), publicat sota llicència CC0.

Conté unes 25.000 partides rankejades de solo queue de nivell Platí. Les dades inclouen una fila per partida i per instant de temps, cosa que dona un total de 242.572 files i 59 columnes.

En el 41% de les partides l'última fila és posterior a `gameDuration`, és a dir, descriu una partida que ja s'ha acabat. Elimino aquestes files abans de separar les dades, i en queden 232.274 de 24.891 partides.

- **Atribut a predir:** `hasWon`, que indica si l'equip blau ha guanyat
- **Tasca:** classificació binària
- **Freqüència:** una observació cada 2 minuts

Les dades no s'inclouen al repositori perquè ocupen massa espai. Es poden descarregar des de Kaggle i desar-les a `data/lol_ranked_games.csv`.

## Com he plantejat el projecte

Com que cada partida apareix en diverses files (una per cada instant mesurat), he separat les dades agrupant-les per `gameId`. D'aquesta manera, totes les observacions d'una mateixa partida queden al mateix conjunt i evito que una mateixa partida aparegui alhora a l'entrenament i al test (*data leakage*).

He dividit les dades en:

- 80% de les partides per a entrenament
- 20% de les partides per a test
- Validació creuada de 5 parts dins del 80% d'entrenament, mantenint la proporció de victòries a cada part

Totes les particions es fan a nivell de partida mitjançant `StratifiedGroupKFold`.

No he inclòs `gameDuration` com a atribut, ja que només es coneix quan acaba la partida (només el faig servir per al filtre anterior). També he eliminat les quatre columnes constants i `isFirstBlood`, perquè aporta la mateixa informació que `kills > 0`. Aquesta decisió es documenta al notebook 01.

Tot el preprocessament (escalat, atributs d'interacció i selecció d'atributs) s'ha ajustat exclusivament amb les dades d'entrenament, dins de pipelines de scikit-learn.

### Models comparats

He comparat:

- Regressió logística
- KNN
- Random Forest
- HistGradientBoosting
- Baseline de la classe majoritària
- Baseline que prediu que guanyarà l'equip amb més or

Per a cada model he fet validació creuada i una cerca d'hiperparàmetres amb `GridSearchCV`.

He utilitzat la ROC-AUC com a mètrica principal i també he calculat l'accuracy, una mètrica adequada perquè les classes estan equilibrades.

Abans d'entrenar, vaig fixar la següent regla d'elecció: escullo el model amb millor ROC-AUC mitjana, tret que un model més senzill quedi a menys d'una desviació estàndard.

## Resultats

### Comparació dels models

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Baseline: classe majoritària | 0,500 | 50,2% |
| Baseline: qui porta més or | 0,856 ± 0,003 | 77,4% |
| **Regressió logística** | **0,874 ± 0,005** | **78,6%** |
| HistGradientBoosting | 0,873 ± 0,005 | 78,6% |
| Random Forest | 0,871 ± 0,005 | 78,5% |
| KNN | 0,862 ± 0,004 | 77,8% |

La relació entre l'avantatge d'or i la victòria té forma de corba en S, que és justament la forma de la regressió logística, i els atributs d'interacció recullen que el pes de l'or canvia amb el minut. Per això els models basats en arbres no la milloren.

La regressió logística va quedar com a model escollit. Obté la millor ROC-AUC mitjana, supera els altres models a les cinc parts de validació creuada i és més senzilla que els models basats en arbres.

**Model final:** regressió logística amb C = 1 i atributs d'interacció or × minut i experiència × minut.

### Avaluació final

Després de triar el model, vaig fer una única avaluació sobre les 4.978 partides del conjunt de test:

| Model | ROC-AUC (IC 95%) | Accuracy (IC 95%) |
|---|---|---|
| **Regressió logística** | **0,873** (0,865–0,880) | **78,8%** (78,0–79,6%) |
| Baseline: qui porta més or | 0,852 (0,842–0,861) | 76,9% (75,9–77,8%) |

Els intervals de confiança s'han calculat amb *bootstrap* a nivell de partida. Els resultats del test són coherents amb els obtinguts a la validació creuada.

També he avaluat la calibració del model. El *Brier score* és de 0,145; per exemple, quan el model diu que un equip té un 75% de probabilitats de guanyar, aquest equip acaba guanyant aproximadament tres de cada quatre vegades.

## A partir de quin minut es pot predir amb fiabilitat?

Abans de mirar el conjunt de test, vaig definir un minut com a fiable quan l'accuracy sobre les partides que encara es juguen era almenys del 80%.

| Model | Primer minut fiable | Fiable fins al minut |
|---|---|---|
| **Regressió logística** | **20** (a prop del llindar, amb més seguretat a partir del 22) | 32 |
| Baseline: qui porta més or | 22 | 26 |

Al test, la regressió logística s'avança uns dos minuts a la regla de l'or i continua sent fiable sis minuts més. Tard a la partida només queden les igualades, i a partir del minut 32 el model també baixa del 80%.

La validació creuada no mostra clarament que el model hi arribi abans. Allà el model arriba al 80% al minut 20 i la regla de l'or al 22, però al minut 20 la regla de l'or ja és al 79,9%.

Puc resumir els resultats així:

- Quan el model assigna una probabilitat del 80% o més a un equip, encerta més del 90% de les vegades a tots els minuts fins al 36. Al minut 38 és un 89%, i més endavant hi ha massa poques partides per dir-ho.
- Al minut 10, això passa aproximadament en una de cada quatre partides.
- Al minut 26, passa en gairebé dues de cada tres.
- Els errors se solen concentrar en les partides igualades:
  - Amb menys de 1.000 d'or de diferència, el model encerta el 62% de les vegades.
  - Amb més de 7.000 d'or de diferència, l'encerta el 96%.

## Cas d'ús

El model es podria fer servir per mostrar en directe la probabilitat de victòria mentre es retransmet una partida de nivell Platí, actualitzada cada 2 minuts a partir del minut 10. Com que està ben calibrat, el percentatge es pot ensenyar tal com surt.

## API

El model final també està disponible com una petita API web (FastAPI). Necessita Python 3.12 o superior. Amb les dades a `data/`:

```bash
pip install -r api/requirements.txt
python -m api.train          # entrena el model, mostra les mètriques de test i desa api/model.joblib
uvicorn api.main:app
```

Envia l'estat d'una partida a `POST /predict`. Els objectius que no indiquis (dracs, torres, etc.) compten com a no aconseguits.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"frame": 20, "goldDiff": 2500, "expDiff": 1800, "champLevelDiff": 0.4, "kills": 14, "deaths": 10, "assists": 18, "wardsPlaced": 45, "wardsDestroyed": 6, "wardsLost": 5, "destroyedMidOuterTurret": 1}'
```

La resposta conté la probabilitat de victòria de cada equip, el guanyador previst, `clear_favourite` (un equip té un 80% o més) i `reliable_minute` (minuts 20 a 32). La documentació interactiva és a `http://127.0.0.1:8000/docs`.

Els tests s'executen amb `pytest`.

## Limitacions

Les remuntades no es poden preveure bé a partir de l'estat de la partida en aquell moment. Aquestes dades només inclouen partides de nivell Platí i no contenen informació sobre els campions seleccionats ni sobre la composició dels equips.

Cal entendre els resultats com una mesura del rendiment en aquest tipus de partides, i no necessàriament com una conclusió general per a tots els nivells i modes de joc.

## Reproduir el projecte

Els processos aleatoris utilitzen una llavor fixada per garantir la reproductibilitat.

L'estructura del repositori és:

```text
lol-early-win-prediction/
├── api/           # API web del model final
├── data/          # base de dades, no inclosa al repositori
├── figures/       # figures per a la presentació
├── notebooks/
│   ├── lol_winner_prediction_en.ipynb   # anglès, exploració i models
│   ├── 01_exploracio.ipynb              # català, exploració
│   └── 02_models_i_resultats.ipynb      # català, models i resultats
├── tests/         # tests de l'API
├── README.md
├── README.ca.md
└── requirements.txt
```

Per reproduir els resultats:

1. Descarrega `lol_ranked_games.csv` des de la [pàgina de Kaggle](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games).
2. Desa el fitxer a la carpeta `data/`.
3. Amb Python 3.12 o superior, instal·la les dependències indicades a `requirements.txt`.
4. Executa els notebooks `01_exploracio.ipynb` i `02_models_i_resultats.ipynb` en ordre (o `lol_winner_prediction_en.ipynb`, en anglès).

El temps d'execució depèn de l'ordinador i de l'entorn utilitzat. El notebook `02_models_i_resultats.ipynb` pot trigar força estona, principalment a causa de les cerques d'hiperparàmetres de KNN i Random Forest.

## Autors

- Adam Perez (GitHub: [adam-perez25](https://github.com/adam-perez25))

## Declaració d'ús d'IA

He utilitzat **Claude** d'Anthropic com a assistent durant el projecte:

- per fer un primer esborrany del codi i dels textos;
- per revisar els resultats i comprovar afirmacions sobre les dades.

He revisat i modificat tots els esborranys, he pres les decisions del projecte i he verificat que les conclusions siguin compatibles amb les dades. Quan una afirmació no em quadrava, l'he qüestionada i l'he contrastada amb les dades, per exemple quan vaig investigar el significat real de `isFirstBlood` o `isFirstTower`.
