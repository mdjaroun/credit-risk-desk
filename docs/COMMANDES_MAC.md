# Exécuter Credit Risk Desk sur macOS

## Démarrage

Installer Python 3.12, puis exécuter ces commandes dans le Terminal.

```bash
git clone https://github.com/mdjaroun/credit-risk-desk.git
cd credit-risk-desk
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Le serveur affiche une adresse locale à ouvrir dans le navigateur. Le modèle entraîné et le jeu de données sont inclus dans le dépôt.

## Tests et réentraînement

Depuis la racine du projet, activer l’environnement puis lancer les tests. Le réentraînement réécrit les artefacts du modèle et les résultats dans `models/` et `reports/`.

```bash
source .venv/bin/activate
python -m pytest -q
PYTHONPATH=src python -m credit.train
```

## Exécution avec Docker

```bash
docker build -t credit-risk-desk .
docker run --rm -p 8501:8501 credit-risk-desk
```

L’application est alors disponible sur le port 8501. Les visuels du dossier [screenshots](screenshots/) sont des maquettes d’interface réalisées avec les sorties du modèle. Les graphiques de l’évaluation sont disponibles dans [reports/figures](../reports/figures/).
