import pandas as pd
from transformers import pipeline

# Charger les données Bluesky
bluesky_path = "../../outputs/bluesky_classifier_predictions.csv"
df = pd.read_csv(bluesky_path)

# Vérification de la colonne texte
if 'cleaned_tweet' not in df.columns:
    raise ValueError("La colonne 'cleaned_tweet' est absente dans les données Bluesky")

# Charger le modèle d'analyse émotionnelle
emotion_model = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)

# Fonction pour analyser les émotions d'un tweet
def analyze_emotions(text):
    try:
        result = emotion_model(text[:512])  # tronquer si trop long
        sorted_result = sorted(result[0], key=lambda x: x['score'], reverse=True)
        return ", ".join([f"{r['label']} : {r['score'] * 100:.1f}%" for r in sorted_result])
    except Exception as e:
        return f"Erreur: {str(e)}"

# Appliquer au DataFrame
df['emotion_analysis'] = df['cleaned_tweet'].apply(analyze_emotions)

# Sauvegarder dans un nouveau CSV
output_path = "../../outputs/bluesky_emotion_classifier_fakenews.csv"
df.to_csv(output_path, index=False)

print(f"Analyse émotionnelle enregistrée dans {output_path}")
