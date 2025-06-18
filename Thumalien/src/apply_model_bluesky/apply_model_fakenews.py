
import pandas as pd
import joblib

# Charger le modèle entraîné 
model_path = '../../models/logreg_fakeNews.pkl'  
pipeline = joblib.load(model_path)

# Charger les données Bluesky nettoyées
bluesky_path = "../../outputs/bluesky_cleaned.csv"  # adapte le chemin
df_bluesky = pd.read_csv(bluesky_path)

# Vérification colonne nettoyée
if 'cleaned_tweet' not in df_bluesky.columns:
    raise ValueError("La colonne 'cleaned_tweet' est absente dans les données Bluesky")

# Prédire les probabilités avec le modèle
probas = pipeline.predict_proba(df_bluesky['cleaned_tweet'])[:, 1]

# Appliquer le seuil optimal (par ex. 0.35)
threshold = 0.58

# Remplacer la colonne 'BinaryNumTarget' par les prédictions binaires
df_bluesky['BinaryNumTarget'] = (probas >= threshold).astype(int)

# Optionnel : ajouter une colonne avec la probabilité pour info
df_bluesky['BinaryNumTarget_proba'] = probas

# Sauvegarder les résultats mis à jour
output_path = "../../outputs/bluesky_fakenews_prediction.csv"
df_bluesky.to_csv(output_path, index=False)

print(f"Prédictions appliquées et sauvegardées dans {output_path}")



