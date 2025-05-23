import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def compare_with_reliable_sources(df_bluesky, df_truthseeker):
    # Filtrer les vrais tweets (vérifiés) dans le dataset truthseeker
    reliable_sources = df_truthseeker[df_truthseeker["BinaryNumTarget"] == 1]["cleaned_tweet"].dropna().tolist()

    # Vectorisation TF-IDF sur tous les textes combinés
    vectorizer = TfidfVectorizer().fit(reliable_sources + df_bluesky["cleaned_tweet"].dropna().tolist())
    verified_vectors = vectorizer.transform(reliable_sources)
    bluesky_vectors = vectorizer.transform(df_bluesky["cleaned_tweet"].fillna(""))

    # Calcul de la similarité cosinus
    similarities = cosine_similarity(bluesky_vectors, verified_vectors)

    # Calcul du score de similarité maximal
    scores = similarities.max(axis=1) * 100
    scores = scores.round(1)

    # Formater les scores comme commentaire unique dans une seule colonne
    scores_series = pd.Series(scores)
    df_bluesky["source_match_score(%)"] = scores_series.apply(
        lambda x: f"Correspondance avec des sources fiables : {x}%" if x > 0 else "Aucune correspondance détectée"
    )

    return df_bluesky


if __name__ == "__main__":
    bluesky_path = "../../outputs/bluesky_emotion_classifier_fakenews.csv"
    truthseeker_path = "../../outputs/Merged_COVID_Tweets.csv"

    df_bluesky = pd.read_csv(bluesky_path)
    df_truthseeker = pd.read_csv(truthseeker_path)

    df_bluesky = compare_with_reliable_sources(df_bluesky, df_truthseeker)

    df_bluesky.to_csv(bluesky_path, index=False)
    print(f"Colonne 'source_match_score(%)' ajoutée au fichier : {bluesky_path}")


