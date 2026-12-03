# Credit Risk Desk

Credit Risk Desk estime le risque de défaut de paiement à un mois à partir de six mois d’historique de carte de crédit. L’application Streamlit permet de suivre le portefeuille, d’examiner un dossier individuel et de simuler l’effet de deux seuils de décision sur les acceptations, les revues manuelles et les refus.

**Sur 6 000 dossiers de test, le modèle calibré atteint une ROC-AUC de 0,781.** Avec les seuils du scénario étudié, le taux de défaut observé passe de 7,3 % dans le groupe « acceptation » à 66,6 % dans le groupe « refus ».

[Rapport d’analyse (PDF)](docs/Credit_Risk_Rapport.pdf) · [Résultats détaillés](reports/metrics.json) · [Simulation de décision](reports/policy_report.csv)

## Simulation sur le jeu de test

| Décision simulée | Probabilité de défaut estimée | Dossiers | Défauts observés |
|---|---|---:|---:|
| Acceptation | Moins de 12,5 % | 2 237 | 164 (7,3 %) |
| Revue manuelle | De 12,5 % à moins de 50 % | 3 017 | 666 (22,1 %) |
| Refus | À partir de 50 % | 746 | 497 (66,6 %) |

La moitié des dossiers nécessiteraient une revue manuelle dans ce scénario. Les seuils dépendent des coûts attribués à un défaut, à un refus injustifié et à une revue. Le score de 300 à 850 est une échelle propre au projet.

![Calibration du risque de défaut avant et après ajustement isotonique](reports/figures/calibration.png)

## Données et évaluation

Le jeu **UCI Default of Credit Card Clients** couvre 30 000 titulaires de cartes à Taïwan en 2005. Le modèle utilise les retards de paiement, les montants facturés et remboursés, la limite de crédit et le niveau d’études. Le sexe, l’âge et la situation matrimoniale sont réservés à l’audit par groupe.

La sélection compare régression logistique, forêt aléatoire et gradient boosting par validation croisée à cinq plis sur 24 000 dossiers. Le gradient boosting retenu est ensuite calibré par régression isotonique. Sur le jeu de test, l’erreur de calibration moyenne pondérée (ECE) passe de 0,203 à 0,013 et le score de Brier de 0,181 à 0,134.

L’audit compare les taux de refus, les erreurs et la performance selon les groupes. Le découpage aléatoire d’un échantillon historique permet une comparaison interne. Il ne mesure ni la dérive dans le temps ni la performance sur des demandeurs actuels.

## Lancer l’application

Le dépôt contient les données et le modèle entraîné. Depuis un terminal, avec Python 3.12 installé :

```bash
git clone https://github.com/mdjaroun/credit-risk-desk.git
cd credit-risk-desk
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Ouvrir l’adresse locale affichée par Streamlit. Sous Windows PowerShell, activer l’environnement avec `.venv\Scripts\Activate.ps1`.

## Reproduire l’analyse

Depuis la racine du dépôt, dans l’environnement activé :

```bash
python -m pytest -q
PYTHONPATH=src python -m credit.train
```

Le réentraînement actualise le modèle et les résultats. Les fichiers de référence correspondent à une comparaison réalisée sans XGBoost.

| Ressource | Contenu |
|---|---|
| [Code du modèle](src/credit/) | Préparation des variables, entraînement, évaluation et prédiction |
| [Application](app/streamlit_app.py) | Interface Streamlit |
| [Résultats](reports/) | Métriques, tableaux et figures |
| [Données](data/README.md) | Source, attribution et empreinte du fichier |

Code sous [licence MIT](LICENSE).
