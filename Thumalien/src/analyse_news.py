import pandas as pd
import joblib

def ajouter_probabilites_resume(df, pipeline, texte_col='cleaned_tweet'):

    proba = pipeline.predict_proba(df[texte_col])
    classes = pipeline.classes_

    resumes = []
    for p in proba:
        parts = [f"{cls} : {prob*100:.0f}%" for cls, prob in zip(classes, p)]
        resumes.append(", ".join(parts))

    df['classification_prob'] = resumes
    return df

if __name__ == "__main__":
    # Charger le modèle entraîné
    pipeline = joblib.load("../models/logreg_classifier_balanced.pkl")

    # Charger les données
    df = pd.read_csv("../outputs/Merged_COVID_Tweets.csv")

    # Normaliser le nom de la colonne texte 
    if 'cleaned_tweet_model' in df.columns:
        df.rename(columns={'cleaned_tweet_model': 'cleaned_tweet'}, inplace=True)

    # Nettoyer les données : supprimer lignes sans texte
    df = df.dropna(subset=['cleaned_tweet']).copy()
    df = df[df['cleaned_tweet'].str.strip() != '']

    # Ajouter la colonne avec le résumé des %
    df = ajouter_probabilites_resume(df, pipeline, texte_col='cleaned_tweet')

    # Afficher un aperçu
    print(df[['cleaned_tweet', 'classification_prob']].head(5))

    # Sauvegarder le nouveau fichier avec les probabilités
    df.to_csv("../outputs/Merged_COVID_Tweets_with_probs.csv", index=False)
    print("Fichier avec probabilités sauvegardé sous : ../outputs/Merged_COVID_Tweets_with_probs.csv")


