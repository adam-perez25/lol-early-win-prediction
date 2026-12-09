# Quan podem predir el guanyador a League of Legends (solo queue)

**Com de d'hora podem predir quin equip guanyarà una partida rankejada de League of Legends?**

Aquest projecte compara models d'aprenentatge computacional que prediuen el guanyador d'una partida a partir d'estadístiques de joc (or, experiència, morts, objectius) registrades cada 2 minuts, des del minut 10 fins al final. L'objectiu és mesurar com millora la predicció a mesura que avança la partida i trobar el primer moment en què el resultat es pot predir de manera fiable.

Projecte de l'assignatura *Aprenentatge Computacional* (APC), Cas Kaggle 2026.

## Base de dades

- **Origen:** [League of Legends SOLO-Q Ranked Games](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games) (Kaggle, llicència CC0)
- **Contingut:** unes 25.000 partides rankejades de solo queue de nivell Platí, amb una fila per partida cada 2 minuts (242.572 files, 59 columnes)
- **Atribut a predir:** `hasWon`, si l'equip blau ha guanyat la partida
- **Tasca:** classificació binària

Les dades no s'inclouen al repositori per la seva mida. Per reproduir el projecte, descarregueu `lol_ranked_games.csv` des de la [pàgina de Kaggle](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games) i deseu-lo a la carpeta `data/`.

## Metodologia

- Cada partida apareix en diverses files (una per instant de temps), així que totes les particions es fan **agrupant per `gameId`** per evitar *data leakage* entre entrenament i test. Fem servir `StratifiedGroupKFold`: un 80% de les partides per a train i un 20% per a test, amb la mateixa proporció de victòries a tots dos.
- Les columnes que només es coneixen quan acaba la partida (`gameDuration`) s'exclouen dels atributs. També eliminem 4 columnes constants i `isFirstBlood`, que equival a `kills > 0` (vegeu el notebook 01).
- Tot el preprocessament (escalat, atributs d'interacció, selecció d'atributs) s'ajusta només amb les dades d'entrenament, dins de `Pipeline`s de scikit-learn.
- Comparem quatre models (**regressió logística, KNN, Random Forest i HistGradientBoosting**) amb validació creuada de 5 parts per partides i una cerca d'hiperparàmetres (`GridSearchCV`) per a cadascun. Les baselines són la classe majoritària i la regla **"guanya qui porta més or"**.
- La mètrica principal és la **ROC-AUC**, i també mirem l'accuracy, que és vàlida perquè les classes estan equilibrades.
- **Regla d'elecció**, fixada abans d'entrenar: el model amb millor ROC-AUC mitjana, tret que un model més senzill quedi a menys d'una desviació.
- **Criteri de fiabilitat**, fixat abans de mirar el test: un minut és fiable si l'accuracy sobre les partides que encara es juguen és ≥ 80%.
- El conjunt de test s'utilitza una sola vegada, al final, amb el model final ja triat.

## Resultats

### Comparació de models (validació creuada al train)

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Baseline: classe majoritària | 0,500 | 50,2% |
| Baseline: guanya qui porta més or | 0,866 ± 0,003 | 78,2% |
| **Regressió logística** (amb interaccions or × minut) | **0,883 ± 0,002** | **79,6%** |
| HistGradientBoosting | 0,882 ± 0,002 | 79,5% |
| Random Forest | 0,880 ± 0,002 | 79,3% |
| KNN | 0,872 ± 0,002 | 78,5% |

El model escollit és la **regressió logística**: té la millor ROC-AUC mitjana, supera els altres models a les 5 parts de la validació creuada i és el més senzill. Els models basats en arbres no la milloren: la relació entre l'avantatge d'or i la victòria té forma de corba en S, i la dependència del minut ja la recullen els atributs d'interacció.

### Avaluació final (test, 4.984 partides)

| | ROC-AUC (IC 95%) | Accuracy (IC 95%) |
|---|---|---|
| **Regressió logística** | **0,883** (0,875-0,890) | **79,4%** (78,6-80,1%) |
| Baseline: guanya qui porta més or | 0,864 (0,854-0,872) | 78,0% (77,0-78,8%) |

Els intervals de confiança s'han calculat amb *bootstrap* per partides. Els resultats al test coincideixen amb els de la validació creuada. El model està ben calibrat (*Brier score* de 0,140): quan diu "75%", l'equip blau guanya aproximadament 3 de cada 4 vegades.

### A partir de quin minut és fiable la predicció

| | Primer minut amb accuracy ≥ 80% | Fiable fins al minut |
|---|---|---|
| **Regressió logística** | **18** (just al llindar), amb seguretat a partir del 20 | 40 |
| Baseline: guanya qui porta més or | 20 | 32 |

- El model s'avança uns 2 minuts a la regla de l'or i, sobretot, **continua sent fiable a les partides llargues**, quan les partides que queden són les igualades i l'or decideix menys.
- **Partida a partida:** quan el model dona un 80% o més a un equip, encerta més del 90% de les vegades a qualsevol minut. Al minut 10 això ja passa en una de cada quatre partides, i al minut 26 en dues de cada tres.
- **Errors:** es concentren a les partides igualades. Amb menys de 1.000 d'or de diferència el model encerta el 62% de les vegades, i amb més de 7.000, el 96%.
- **Limitacions:** les remuntades no es poden preveure amb l'estat de la partida en aquell moment. Les dades només són de nivell Platí, i no inclouen els campions ni la composició dels equips.

## Estructura del repositori

```
lol-early-win-prediction/
├── data/          # base de dades (no inclosa, vegeu l'apartat Base de dades)
├── figures/       # figures per a la presentació
├── notebooks/
│   ├── 01_exploracio.ipynb          # anàlisi exploratòria i decisions sobre les dades
│   └── 02_models_i_resultats.ipynb  # partició, baselines, models, avaluació i conclusions
├── README.md
└── requirements.txt
```

## Com executar el projecte

1. Cloneu el repositori:
   ```bash
   git clone https://github.com/adam-perez25/lol-early-win-prediction.git
   cd lol-early-win-prediction
   ```
2. Creeu un entorn virtual i instal·leu les dependències:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   pip install -r requirements.txt
   ```
3. Descarregueu la base de dades a `data/` (vegeu l'apartat Base de dades).
4. Executeu els notebooks de `notebooks/` en ordre. El notebook 01 triga menys d'un minut. El 02 triga entre 15 i 20 minuts, sobretot per les cerques d'hiperparàmetres del KNN i del Random Forest.

Tots els processos aleatoris fan servir una llavor (*seed*) fixada per garantir la reproductibilitat.

## Autors

- Adam Perez (GitHub: [adam-perez25](https://github.com/adam-perez25))

## Declaració d'ús d'IA

He fet servir **Claude** (Anthropic), un assistent d'IA, durant tot el projecte:

- per comparar bases de dades candidates i definir l'objectiu del treball;
- per escriure un primer esborrany del codi i dels textos dels notebooks, del README i de la presentació;
- per revisar resultats i comprovar afirmacions sobre les dades.

He revisat i editat els esborranys, he pres les decisions del projecte i he comprovat que les afirmacions es corresponen amb les dades. Quan una afirmació no em quadrava, l'he qüestionada i l'hem verificat amb les dades (per exemple, el significat real de `isFirstBlood`).