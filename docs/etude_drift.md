# Étude du data drift

**Question** : si les clients changent par rapport à ceux de l'entraînement, le voit-on à temps ?

Il n'y a pas encore de vraie production. Le trafic est simulé : 4 000 dossiers de clients que le
modèle n'a jamais vus, envoyés un par un à l'API lancée dans Docker.

## Méthode

- **Référence** : 5 000 clients d'entraînement tirés au hasard, avec le score que le modèle leur donne.
- **Champs surveillés** : les 11 champs clés de l'API et le score. Surveiller les 371 features
  déclencherait des alertes pour rien : 14 d'entre elles sont signalées sur 1 000 clients sans drift.
- **Mesure** : distance de Wasserstein normalisée, calculée par Evidently. Elle dit de combien il faut
  déplacer les valeurs d'un groupe pour obtenir l'autre, en nombre d'écarts-types.
- **Valeurs manquantes** : Evidently les ignore dans cette distance. Leur taux est donc comparé à part.

## Choix des seuils

100 tirages de clients **sans drift** : toute alerte est fausse.

| Appels analysés ensemble | Tirages avec au moins une fausse alerte |
|---|---|
| 500 | 45 % |
| 1 000 | 3 % |
| **2 000** | **0 %** (plus grande distance : 0,091) |

**Décision** : fenêtres de 2 000 appels, alerte à partir de 0,1. Pas d'analyse sous 1 000 appels
réussis. Pour les valeurs manquantes, alerte à partir de 10 points d'écart (2,8 au plus sans drift,
sur 50 tirages).

## Résultats

Scénario de la seconde période, une crise économique : revenu, `EXT_SOURCE_2` et `EXT_SOURCE_3`
baissent de 20 %, et 8 % des dossiers sont envoyés avec un revenu négatif.

| | Période normale | Période avec drift | Alerte à partir de |
|---|---|---|---|
| Distance `EXT_SOURCE_2` | 0,040 | **0,537** | 0,1 |
| Distance `EXT_SOURCE_3` | 0,041 | **0,449** | 0,1 |
| Distance du score | 0,019 | **0,333** | 0,1 |
| Distance du revenu | 0,045 | **0,328** | 0,1 |
| Plus grande distance des 8 autres champs | 0,064 | 0,046 | 0,1 |
| Taux d'erreur | 0,8 % | **7,2 %** | 5 % |
| Latence p50 / p95 | 14 / 23 ms | 14 / 19 ms | p95 : 100 ms, puis 20 ms après l'optimisation |
| Crédits refusés | 30,7 % | 42,8 % | – |

- L'analyse retrouve les 3 champs modifiés, et aucun autre champ d'entrée.
- Le score dérive aussi. Sur les **mêmes** clients, le scénario fait passer les refus de 30,9 % à
  42,1 % : la hausse vient bien du scénario, pas du tirage des clients.

![Période avec drift](../reports/figures/02_dashboard_drift.png)

## Points de vigilance

1. **Un drift n'est pas une erreur du modèle.** Il dit que les clients ont changé. Pour savoir si le
   modèle se trompe, il faut connaître les vrais défauts de paiement, qui n'arrivent que des mois plus
   tard. Le drift sert d'alerte en attendant.
2. **Chercher la cause avant de réentraîner.** Une erreur de saisie ou un changement d'unité en amont
   produit la même alerte qu'une vraie crise.
3. **Le scénario est favorable.** Il est brutal et touche 3 champs importants. Une dérive lente, ou
   sur une feature non surveillée, passerait inaperçue.
4. **Il faut du volume.** Avec peu d'appels par jour, une fenêtre de 2 000 met longtemps à se remplir.
5. **Le p95 cache les appels les plus lents.** 3,4 % des appels prennent environ 90 ms au lieu de 14.
   Le p95 ne les voit pas, car ils sont moins de 5 %. L'histogramme du dashboard les montre.
   Cause trouvée et corrigée depuis : voir le [rapport d'optimisation](rapport_optimisation.md).
6. **Données personnelles.** Aucun identifiant client n'est demandé ni stocké, mais un dossier de 365
   valeurs reste une donnée personnelle. Il est donc gardé 90 jours (durée à valider par
   l'entreprise), n'apparaît jamais dans les logs, et n'est pas conservé si l'API le refuse.
7. **Stockage.** Un appel occupe 5,5 Ko en base, soit environ 5,5 Go par million d'appels.
