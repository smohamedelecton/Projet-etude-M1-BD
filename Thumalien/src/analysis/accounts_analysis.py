import pandas as pd
from suspect_account import account_credibility
from interactions_account import account_interaction

# Charger les données déjà enrichies
csv_path = "../../outputs/bluesky_emotion_classifier_fakenews.csv"
df = pd.read_csv(csv_path)

# Appliquer les analyses
df = account_credibility(df)
df = account_interaction(df)

# Sauvegarder dans le même fichier ou un nouveau
df.to_csv(csv_path, index=False)
print(f"Analyse des comptes suspects ajoutée à : {csv_path}")
