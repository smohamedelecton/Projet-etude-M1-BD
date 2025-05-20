import pandas as pd
import joblib

# Charger le modèle RF fusion entraîné
model_path = "../../models/rf_classifier_fusion.pkl"
pipeline = joblib.load(model_path)

# Charger les données Bluesky
bluesky_path = "../../outputs/bluesky_fakenews_prediction.csv"
df_bluesky = pd.read_csv(bluesky_path)

# Colonnes numériques attendues
numeric_cols = [
    'followers_count', 'friends_count', 'statuses_count', 'listed_count',
    'mentions', 'quotes', 'replies', 'retweets', 'favourites'
]

# Ajouter les colonnes manquantes si besoin
for col in numeric_cols:
    if col not in df_bluesky.columns:
        df_bluesky[col] = 0

# Nettoyer les colonnes numériques (convertir en float, remplacer erreurs par 0)
for col in numeric_cols:
    df_bluesky[col] = pd.to_numeric(df_bluesky[col], errors='coerce').fillna(0)

# Vérifier colonne texte
if 'cleaned_tweet' not in df_bluesky.columns:
    raise ValueError("La colonne 'cleaned_tweet' est absente dans les données Bluesky")

# Préparer les données pour prédiction
X = df_bluesky[['cleaned_tweet'] + numeric_cols]

# Vérifier types et contenu avant prédiction
print(X.dtypes)
print(X.head())

# Prédire avec le modèle RF
df_bluesky['predicted_category'] = pipeline.predict(X)

# Sauvegarder les résultats
output_path = "../../outputs/bluesky_classifier_predictions.csv"
df_bluesky.to_csv(output_path, index=False)

print(f"Prédictions RF appliquées et sauvegardées dans {output_path}")


