# Fiche d'entretien : Credit Risk Desk

## Pitch en 30 secondes
« J'ai construit un outil de scoring de crédit sur 30 000 clients de cartes bancaires. Il prédit la probabilité de défaut, la
convertit en score de 300 à 850 et propose une décision approuver / revue manuelle / refuser, dont les seuils viennent d'un calcul
de coûts. Je l'ai calibré, expliqué, audité pour l'équité et testé (51 tests). L'AUC est de 0,78 sur 6 000 clients mis de côté. »

## Chiffres à connaître (tous mesurés sur le jeu de test de 6 000 clients)
* ROC-AUC 0,781 ; Gini 0,562 ; KS 0,424 ; PR-AUC 0,559 ; Brier 0,134.
* Calibration : ECE de 0,203 avant à 0,013 après calibration isotonique.
* Taux de défaut global 22,1 % ; approuvés 37 % (7,3 % de défauts), revue 50 % (22,1 %), refusés 12 % (66,6 %).
* Modèles comparés (AUC en validation croisée) : logistique 0,763 ; logistique équilibrée 0,767 ; gradient boosting 0,786 ; forêt aléatoire 0,787.
* Variable la plus importante : statut de remboursement du dernier mois (baisse d'AUC 0,077 si mélangée).

## Choix à justifier
1. **Pas de fuite de données** : tout le prétraitement est dans un Pipeline, ajusté seulement sur le train ; test utilisé une fois.
2. **Pourquoi gradient boosting et pas la forêt ?** Règle fixée à l'avance : meilleur AUC de validation croisée, mais le plus simple
   l'emporte à 0,002 près. L'écart (0,7868 contre 0,7861) est dans le bruit (écart-type 0,004).
3. **Pourquoi calibrer ?** Les modèles d'arbres sont sur-confiants (ECE 0,20) ; pour fixer des seuils en coût, il faut de vraies probabilités.
4. **Seuils par les coûts** : refuser si PD >= 0,5 (1 - coût de revue / coût du bon client perdu) ; approuver si PD < 0,125 (= coût de revue / coût du défaut).
   **Les coûts (4 / 1 / 0,5) sont des hypothèses illustratives**, pas des mesures : à le dire clairement.
5. **Score** : convention du projet (600 = 10 contre 1, 40 points = cotes doublées), pas un score FICO.
6. **Équité** : sexe, âge, situation familiale ne sont jamais des entrées du modèle ; ils servent uniquement à l'audit (écarts de taux de refus : 0,7 pt sexe, 3,2 pts âge, 6,2 pts éducation).
   Un écart déclenche une enquête, il ne prouve pas une discrimination.
7. **Stabilité (PSI)** : 0,001 entre train et test, attendu car même tirage aléatoire ; l'outil sert surtout à surveiller un portefeuille réel.

## Questions probables
* *Pourquoi l'AUC n'est-elle que de 0,78 ?* C'est typique de ce jeu (6 mois d'historique, pas de revenu ni de données bureau). Le modèle classe bien
  mais ne prédit pas tout : 12 % des défaillants sont approuvés, 37 % sont refusés.
* *Pourquoi pas l'accuracy ?* Avec 22 % de défauts, elle est trompeuse ; on suit AUC, KS, calibration et coût.
* *Comment expliquer une décision à un client ?* Explication locale par groupes de variables (on remplace un groupe par des valeurs
  d'un échantillon d'entraînement) : ce sont des associations, pas des causes.
* *Qu'est-ce que le KS ?* Écart maximal entre les distributions cumulées des bons et des mauvais payeurs : 0,42.
* *Et en production ?* Surveiller PSI et calibration, ré-estimer les coûts avec le métier, valider juridiquement (explicabilité, équité).

## Limites à dire spontanément
Données taïwanaises de 2005 ; coûts illustratifs ; pas de XGBoost ni SHAP dans mes résultats (non installés dans mon environnement) ;
interface Streamlit non lancée dans un navigateur par moi (captures issues d'une réplique HTML) ; copie des données issue d'un miroir GitHub (checksum et chiffres publiés vérifiés).
