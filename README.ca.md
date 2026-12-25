# Quan podem predir el guanyador a League of Legends (solo queue)

**Com de d'hora podem predir quin equip guanyarà una partida rankejada?**

Aquest projecte compara models d'aprenentatge computacional que intenten predir el guanyador d'una partida de League of Legends a partir de les estadístiques de joc (or, experiència, morts i objectius) registrades cada dos minuts, des del minut 10 fins al final de la partida.

L'objectiu és mesurar com millora la predicció a mesura que avança la partida i trobar el primer moment en què el resultat es pot predir de manera fiable.

## Base de dades

He fet servir el conjunt de dades [League of Legends SOLO-Q Ranked Games](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games), publicat sota llicència CC0.

Conté unes 25.000 partides rankejades de solo queue de nivell Platí. Les dades inclouen una fila per partida i per instant de temps, cosa que dona un total de 242.572 files i 59 columnes.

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

No he inclòs `gameDuration` com a atribut, ja que només es coneix quan acaba la partida. També he eliminat les quatre columnes constants i `isFirstBlood`, perquè aporta la mateixa informació que `kills > 0`. Aquesta decisió es documenta al notebook 01.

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
| Baseline: qui porta més or | 0,866 ± 0,003 | 78,2% |
| **Regressió logística** | **0,883 ± 0,002** | **79,6%** |
| HistGradientBoosting | 0,882 ± 0,002 | 79,5% |
| Random Forest | 0,880 ± 0,002 | 79,3% |
| KNN | 0,872 ± 0,002 | 78,5% |

La relació entre l'avantatge d'or i la victòria té forma de corba en S, que és justament la forma de la regressió logística, i els atributs d'interacció recullen que el pes de l'or canvia amb el minut. Per això els models basats en arbres no la milloren.

La regressió logística va quedar com a model escollit. Obté la millor ROC-AUC mitjana, supera els altres models a les cinc parts de validació creuada i és més senzilla que els models basats en arbres.

**Model final:** regressió logística amb C = 1 i atributs d'interacció or × minut i experiència × minut.

### Avaluació final

Després de triar el model, vaig fer una única avaluació sobre les 4.984 partides del conjunt de test:

| Model | ROC-AUC (IC 95%) | Accuracy (IC 95%) |
|---|---|---|
| **Regressió logística** | **0,883** (0,875–0,890) | **79,4%** (78,6–80,1%) |
| Baseline: qui porta més or | 0,864 (0,854–0,872) | 78,0% (77,0–78,8%) |

Els intervals de confiança s'han calculat amb *bootstrap* a nivell de partida. Els resultats del test són coherents amb els obtinguts a la validació creuada.

També he avaluat la calibració del model. El *Brier score* és de 0,140; per exemple, quan el model diu que un equip té un 75% de probabilitats de guanyar, aquest equip acaba guanyant aproximadament tres de cada quatre vegades.

## A partir de quin minut es pot predir amb fiabilitat?

Abans de mirar el conjunt de test, vaig definir un minut com a fiable quan l'accuracy sobre les partides que encara es juguen era almenys del 80%.

| Model | Primer minut fiable | Fiable fins al minut |
|---|---|---|
| **Regressió logística** | **18** (just al llindar, amb més seguretat a partir del 20) | 40 |
| Baseline: qui porta més or | 20 | 32 |

La regressió logística s'avança uns dos minuts a la regla de l'or i continua sent fiable a les partides llargues. Això és especialment útil quan les partides més igualades segueixen actives i l'avantatge d'or decideix menys.

Puc resumir els resultats així:

- Quan el model assigna una probabilitat del 80% o més a un equip, encerta més del 90% de les vegades, independentment del minut.
- Al minut 10, això passa aproximadament en una de cada quatre partides.
- Al minut 26, passa en aproximadament dues de cada tres.
- Els errors se solen concentrar en les partides igualades:
  - Amb menys de 1.000 d'or de diferència, el model encerta el 62% de les vegades.
  - Amb més de 7.000 d'or de diferència, l'encerta el 96%.

## Cas d'ús

El model es podria fer servir per mostrar en directe la probabilitat de victòria mentre es retransmet una partida de nivell Platí, actualitzada cada 2 minuts a partir del minut 10. Com que està ben calibrat, el percentatge es pot ensenyar tal com surt.

## Limitacions

Les remuntades no es poden preveure bé a partir de l'estat de la partida en aquell moment. Aquestes dades només inclouen partides de nivell Platí i no contenen informació sobre els campions seleccionats ni sobre la composició dels equips.

Cal entendre els resultats com una mesura del rendiment en aquest tipus de partides, i no necessàriament com una conclusió general per a tots els nivells i modes de joc.

## Reproduir el projecte

Els processos aleatoris utilitzen una llavor fixada per garantir la reproductibilitat.

L'estructura del repositori és:

```text
lol-early-win-prediction/
├── data/          # base de dades, no inclosa al repositori
├── figures/       # figures per a la presentació
├── notebooks/
│   ├── 01_exploracio.ipynb
│   └── 02_models_i_resultats.ipynb
├── README.md
└── requirements.txt
```

Per reproduir els resultats:

1. Descarrega `lol_ranked_games.csv` des de la [pàgina de Kaggle](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-soloq-ranked-games).
2. Desa el fitxer a la carpeta `data/`.
3. Amb Python 3.12 o superior, instal·la les dependències indicades a `requirements.txt`.
4. Executa els notebooks de la carpeta `notebooks/` en ordre.

El temps d'execució depèn de l'ordinador i de l'entorn utilitzat. El notebook `02_models_i_resultats.ipynb` pot trigar força estona, principalment a causa de les cerques d'hiperparàmetres de KNN i Random Forest.

## Autors

- Adam Perez (GitHub: [adam-perez25](https://github.com/adam-perez25))

## Declaració d'ús d'IA

He utilitzat **Claude** d'Anthropic com a assistent durant el projecte:

- per fer un primer esborrany del codi i dels textos;
- per revisar els resultats i comprovar afirmacions sobre les dades.

He revisat i modificat tots els esborranys, he pres les decisions del projecte i he verificat que les conclusions siguin compatibles amb les dades. Quan una afirmació no em quadrava, l'he qüestionada i l'he contrastada amb les dades, per exemple quan vaig investigar el significat real de `isFirstBlood` o `isFirstTower`.
