# Commandes exactes (MacBook Air M1)

## 1. Prérequis
```bash
git --version || xcode-select --install
brew install python@3.12                     # Python 3.12 recommandé (3.14 : compatibilité xgboost non vérifiée)
brew install --cask docker                   # optionnel
```

## 2. Lancer le projet
```bash
unzip credit-risk-desk.zip && cd credit-risk-desk
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python -m pytest -q                          # 51 tests
PYTHONPATH=src python -m credit.train        # réentraîne (ajoute XGBoost s'il est installé), quelques minutes
streamlit run app/streamlit_app.py           # http://localhost:8501
```
Si le modèle fourni refuse de se charger (autre version de scikit-learn), `python -m credit.train` le recrée.
Après un réentraînement, relisez les chiffres du README avec `reports/metrics.json` et `reports/model_comparison.csv`.
Pour retélécharger les données depuis UCI : `python scripts/download_data.py` (non testé dans mon environnement).
Ajoutez vos propres captures de l'app Streamlit dans `docs/screenshots/` (celles fournies viennent d'une réplique HTML).

## 3. Publier sur GitHub
Créez d'abord un dépôt vide sur github.com (sans README ni licence), puis :
```bash
cd credit-risk-desk
git init -b main
git config user.name "Votre Nom"
git config user.email "vous@exemple.com"
git add .
git commit -m "Add credit risk scoring project"
git remote add origin https://github.com/VOTRE_PSEUDO/credit-risk-desk.git
git push -u origin main
```
Remplacez le nom dans `LICENSE` par le vôtre.
