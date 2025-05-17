import pandas as pd
from utils import load_model

# Charger les données complètes
df = pd.read_csv("data/covid_filtered_cleaned_tweets.csv")

# Charger modèle et vecteur
model, vectorizer = load_model("models/fiability_model.pkl", "models/fiability_vectorizer.pkl")

# Prédiction des scores de fiabilité
X_all = df['cleaned_tweet']
X_all_vect = vectorizer.transform(X_all)
scores = model.predict_proba(X_all_vect)[:, 1]

# Ajout et export
df['fiabilite (%)'] = (scores * 100).round(2)
df.to_csv("outputs/tweets_with_score_fiability.csv", index=False)

print(df[['cleaned_tweet', 'fiabilite (%)']].head())
