# Rapport d'optimisation

**Question** : qu'est-ce qui ralentit l'API, et peut-on l'accélérer sans changer une seule décision ?

**Réponse** : le modèle n'était pas lent, c'est ce qui l'entourait. L'API répond maintenant en 1,5 ms au
lieu de 14,8 (p50), et les appels à 90 ms ont disparu. Les scores sont strictement identiques.

![Temps de réponse avant et après](../reports/figures/05_latence_avant_apres.png)

## 1. Le point de départ

Le suivi en production montrait deux choses : environ 13 ms d'inférence sur 14 ms de réponse, et 3,4 %
d'appels à environ 90 ms.

## 2. Les goulots d'étranglement

**Où part le temps** (`cProfile`, 200 clients) :

| Part | Poste |
|---|---|
| 67 % | MLflow vérifie les 371 colonnes une par une, alors que l'API vient de le faire |
| 5 % | LightGBM, le calcul du score |
| le reste | surtout la construction de DataFrames pandas |

**D'où viennent les appels lents** : du garbage collector, qui met Python en pause pour nettoyer la
mémoire. Mesuré dans le conteneur sur 1 000 clients :

| | Appels de plus de 50 ms |
|---|---|
| Normal | 26, pour 26 pauses de 69 ms en moyenne |
| Garbage collector coupé | 0 |

MLflow et pandas créent énormément d'objets : ils déclenchent ces pauses et les rendent longues.

## 3. Les solutions testées

Temps par client, sans HTTP, sur 1 000 clients. Qualité sur les 61 502 clients de test du projet 6.

| Variante | p50 | p99 | AUC | Coût métier | Écart de score max | Décisions changées |
|---|---|---|---|---|---|---|
| MLflow (avant) | 12,12 ms | 88,27 ms | 0,7869 | 0,4884 | – | – |
| LightGBM + DataFrame | 6,89 ms | 10,90 ms | – | – | – | – |
| **LightGBM natif + numpy** | **0,17 ms** | **0,39 ms** | **0,7869** | **0,4884** | **0** | **0** |
| ONNX Runtime (float32) | 0,08 ms | 0,17 ms | 0,7869 | 0,4884 | 0,0069 | 0 |

**Décision : LightGBM natif.** ONNX gagne 0,09 ms de plus, invisible dans une réponse de 1,5 ms. En
échange, il change légèrement certains scores, car il arrondit les nombres (float32), et il ajoute une
conversion à maintenir.

**Écartés sans test** :
- **Quantification, moins d'arbres** : ils viseraient les 5 % déjà rapides, au risque de changer les scores.
- **GPU** : utile pour de gros lots, pas pour un client à la fois sur un modèle de 1,1 Mo.

## 4. Le résultat

Même trafic de 2 000 appels envoyés un par un à l'API dans Docker, avec sa base. Les temps portent sur
les 1 983 appels réussis.

| | Avant | Après | Gain |
|---|---|---|---|
| Réponse p50 | 14,8 ms | 1,5 ms | 10 fois plus rapide |
| Réponse p95 | 18,3 ms | 1,9 ms | 10 fois |
| Réponse p99 | 93,2 ms | 2,2 ms | 43 fois |
| Inférence p50 | 13,5 ms | 0,24 ms | 56 fois |
| Appels de plus de 50 ms | 3,3 % | 0 % | |
| Processeur par appel | 19,3 ms | 3,1 ms | 6 fois moins |
| Mémoire après le trafic | 213 Mio | 80 Mio | 2,7 fois moins |
| Démarrage de l'API | 6,5 s | 1,9 s | 3,4 fois plus rapide |
| Image Docker | 839 Mo | 383 Mo | 2,2 fois plus petite |

L'inférence ne pèse plus que 0,24 ms sur 1,5. Lire et valider le dossier prend 0,08 ms (mesuré à part,
dans le conteneur). Le reste, environ 1,2 ms, est donc le fonctionnement de FastAPI lui-même : aller
plus loin demanderait de changer de framework, pour un gain invisible.

## 5. La configuration retenue

- **Logiciel** : Python 3.12, LightGBM 4.7.0 (la version de l'entraînement) et numpy. MLflow, pandas et
  scikit-learn ne sont plus dans l'image.
- **1 thread par prédiction** : pour un seul client, répartir le calcul coûte plus cher que le faire.
- **Matériel** : 1 cœur et 256 Mo de mémoire suffisent. Avec ces limites, le p50 est de 1,5 ms, le p99
  de 2,3 ms, et 80 Mio sont utilisés.

## 6. Éviter les régressions

- `scripts/exporter_modele.py` produit `model_optimise/` à partir du modèle MLflow, qui reste la source.
- `tests/test_regression_modele.py` compare les deux à chaque push, sur 300 dossiers inventés : mêmes
  features, même seuil, mêmes scores, mêmes décisions. Un écart bloque le déploiement.

## 7. Limites

- Mesures faites sur un ordinateur de bureau sous Windows. Les gains comptent plus que les valeurs.
- Les appels sont envoyés un par un : la tenue avec beaucoup d'appels simultanés n'est pas mesurée.
- Sur environ 6 000 appels mesurés après optimisation, 2 ont dépassé 50 ms, tous deux pendant l'essai
  limité à 1 cœur (51,5 ms au plus).

## Refaire les mesures

```bash
uv sync --all-groups
uv run python -m scripts.comparer_modeles <chemin de dataset.parquet>   # parties 2 et 3
uv run python -m scripts.simuler_trafic normale                         # partie 4, API lancée
uv run python -m scripts.analyser
```
