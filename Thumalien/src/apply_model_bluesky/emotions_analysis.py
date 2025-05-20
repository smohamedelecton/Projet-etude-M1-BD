import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt
import re
from collections import defaultdict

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

# Charger les résultats
df = pd.read_csv("../../outputs/bluesky_emotion_classifier_fakenews.csv")

# Initialiser dictionnaire pour cumuler les scores
emotion_totals = defaultdict(float)
emotion_counts = defaultdict(int)

# Extraire les émotions et leurs pourcentages
for analysis in df['emotion_analysis']:
    if isinstance(analysis, str) and not analysis.startswith("Erreur"):
        emotions = re.findall(r'(\w[\w\s]+) : ([\d\.]+)%', analysis)
        for label, score in emotions:
            emotion_totals[label.strip()] += float(score)
            emotion_counts[label.strip()] += 1

# Moyenne par émotion (facultatif, selon ce que tu veux)
emotion_averages = {emotion: emotion_totals[emotion] / emotion_counts[emotion]
                    for emotion in emotion_totals}

# Trier par score
emotion_averages = dict(sorted(emotion_averages.items(), key=lambda x: x[1], reverse=True))

# Visualisation
plt.figure(figsize=(8, 6))
plt.bar(emotion_averages.keys(), emotion_averages.values(), color='skyblue')
plt.ylabel("Score moyen (%)")
plt.title("Analyse émotionnelle moyenne des tweets Bluesky")
plt.xticks(rotation=45)
plt.tight_layout()

# Enregistrer l’image
output_img_path = "../../visualisation/model_emotion/emotion_analysis_chart.png"
plt.savefig(output_img_path, dpi=300)
print(f"Graphique enregistré dans : {output_img_path}")

plt.show()
