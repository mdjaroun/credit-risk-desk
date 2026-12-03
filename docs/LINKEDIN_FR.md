# Textes LinkedIn (projets)

Les chiffres viennent de reports/metrics.json du projet. Remplacez [lien] par l'adresse du dépôt GitHub.

## Credit Risk Scoring | Modélisation du risque de crédit

Conception d'un outil de scoring de crédit estimant la probabilité de défaut d'un titulaire de carte, la convertissant en score et en décision (approuver, revue manuelle, refuser).

• Données UCI de 30 000 clients : validation, analyse exploratoire, pipeline scikit-learn sans fuite, comparaison de quatre modèles, calibration isotonique du modèle retenu.
• Résultats sur 6 000 clients de test : ROC-AUC 0,781, KS 0,424, erreur de calibration ramenée de 0,203 à 0,013. Taux de défaut observé de 7 % / 22 % / 67 % parmi les clients approuvés / en revue / refusés.
• Décisions fondées sur des coûts illustratifs, explication de chaque décision, audit d'équité par groupes et suivi de stabilité (PSI). 51 tests, Docker.
• Interface web réalisée avec l'aide de l'IA.

GitHub : [lien]
Compétences : Python, scikit-learn, pandas, Streamlit
