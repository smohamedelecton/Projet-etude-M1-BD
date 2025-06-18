from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re

# 1. Chargement des données
BASE_DIR = Path(__file__).parents[2]
csv_path = BASE_DIR / "outputs" / "bluesky_emotion_classifier_fakenews.csv"
if not csv_path.exists():
    raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

df = pd.read_csv(
    csv_path,
    sep=",",
    engine="python",
    on_bad_lines="skip"
)

# Créer dossier analysis_visualisations s'il n'existe pas
visu_dir = BASE_DIR / "visualisation"/"analysis_visualisations"
visu_dir.mkdir(exist_ok=True)

# 2. Extraction des valeurs numériques
df['fiability_score'] = df['fiability_score(%)'].str.extract(r'([\d\.]+)').astype(float)
df['source_match']     = df['source_match_score(%)'].str.extract(r'([\d\.]+)').astype(float)
df['proba_fake']       = df['proba_Fake news']

# 3. Répartition des catégories
counts     = df['predicted_category'].value_counts()
cats       = counts.index.tolist()
vals       = counts.values
colors_bar = ['#66c2a5', '#fc8d62', '#8da0cb']

plt.figure(figsize=(8,6))
plt.bar(cats, vals, color=colors_bar)
plt.title("Répartition des catégories de tweets", color='#333333')
plt.xlabel("Catégorie")
plt.ylabel("Nombre de tweets")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(visu_dir / "repartition_categories.png")
plt.close()

# 4. Boxplot du score de fiabilité par catégorie
data = [df.loc[df['predicted_category']==c, 'fiability_score'] for c in cats]
plt.figure(figsize=(8,6))
plt.boxplot(
    data,
    patch_artist=True,
    boxprops=dict(facecolor='#8da0cb', edgecolor='#4d4d4d'),
    medianprops=dict(color='#e78ac3'),
    whiskerprops=dict(color='#4d4d4d'),
    capprops=dict(color='#4d4d4d')
)
plt.xticks(np.arange(1, len(cats)+1), cats, rotation=45, ha='right')
plt.title("Score de fiabilité par catégorie", color='#333333')
plt.ylabel("Score de fiabilité (%)")
plt.tight_layout()
plt.savefig(visu_dir / "boxplot_fiabilite_par_categorie.png")
plt.close()

# 5. Scatter fiabilité vs. correspondance sources fiables
colors_scatter = {
    'Fake news': '#e78ac3',
    'Information vérifiée': '#66c2a5',
    'Opinion personnelle': '#fc8d62'
}
plt.figure(figsize=(8,6))
for cat, color in colors_scatter.items():
    sub = df[df['predicted_category']==cat]
    plt.scatter(
        sub['source_match'],
        sub['fiability_score'],
        alpha=0.6,
        label=cat,
        color=color
    )
plt.title("Fiabilité vs. Correspondance sources fiables", color='#333333')
plt.xlabel("Correspondance (%)")
plt.ylabel("Score fiabilité (%)")
plt.legend()
plt.tight_layout()
plt.savefig(visu_dir / "scatter_fiabilite_vs_correspondance.png")
plt.close()

# 6. Histogramme de la probabilité Fake news
plt.figure(figsize=(8,6))
plt.hist(df['proba_fake'], bins=20, color='#8da0cb', edgecolor='white')
plt.title("Distribution de la probabilité Fake news", color='#333333')
plt.xlabel("Proba Fake news")
plt.ylabel("Nombre de tweets")
plt.tight_layout()
plt.savefig(visu_dir / "histogramme_proba_fake_news.png")
plt.close()

# 7. Heatmap de corrélation (Matplotlib pur)
numeric = df[[
    'followers_count','friends_count','replies','retweets',
    'favourites','fiability_score','source_match','proba_fake'
]].dropna()
corr = numeric.corr()

plt.figure(figsize=(8,6))
im = plt.imshow(corr, cmap='viridis', vmin=-1, vmax=1)
plt.colorbar(im, fraction=0.046, pad=0.04)
ticks = np.arange(len(corr.columns))
plt.xticks(ticks, corr.columns, rotation=45, ha='right')
plt.yticks(ticks, corr.columns)
plt.title("Matrice de corrélation", color='#333333')
plt.tight_layout()
plt.savefig(visu_dir / "heatmap_correlation.png")
plt.close()

# 8. Histogramme des scores de suspicion (accounts)
if 'score_suspect' in df.columns:
    plt.figure(figsize=(8,6))
    plt.hist(df['score_suspect'], bins=10, color='#e78ac3', edgecolor='black')
    plt.title("Répartition des scores de suspicion des comptes", color='#333333')
    plt.xlabel("Score de suspicion")
    plt.ylabel("Nombre de comptes")
    plt.tight_layout()
    plt.savefig(visu_dir / "histogramme_score_suspect_comptes.png")
    plt.close()

# 8. Histogramme du score d’interactions suspectes
if 'interaction_suspect(%)' in df.columns:
    df['interaction_suspect'] = df['interaction_suspect(%)'].str.replace('%', '').astype(float)

    plt.figure(figsize=(8,6))
    plt.hist(df['interaction_suspect'], bins=20, color='#fc8d62', edgecolor='white')
    plt.title("Distribution des scores d'interactions suspectes", color='#333333')
    plt.xlabel("Score d'interaction suspecte (%)")
    plt.ylabel("Nombre de comptes")
    plt.tight_layout()
    plt.savefig(visu_dir / "histogramme_interaction_suspecte.png")
    plt.close()

    # 9. Heatmap croisée : émotion principale vs catégorie prédite
# Fonction pour extraire l’émotion dominante
def extract_main_emotion(analysis):
    if isinstance(analysis, str) and not analysis.startswith("Erreur"):
        emotions = re.findall(r'([\w\s]+) : ([\d\.]+)%', analysis)
        if emotions:
            # Trier par score décroissant
            emotions = sorted(emotions, key=lambda x: float(x[1]), reverse=True)
            return emotions[0][0].strip()
    return "Inconnu"

# Appliquer la fonction à la colonne
df['main_emotion'] = df['emotion_analysis'].apply(extract_main_emotion)

# Construire un tableau croisé (catégorie prédite × émotion dominante)
cross_tab = pd.crosstab(df['predicted_category'], df['main_emotion'], normalize='index') * 100

# Heatmap
plt.figure(figsize=(10, 6))
plt.imshow(cross_tab, cmap='YlGnBu', aspect='auto')
plt.colorbar(label='Proportion (%)')

# Axes
plt.xticks(np.arange(len(cross_tab.columns)), cross_tab.columns, rotation=45, ha='right')
plt.yticks(np.arange(len(cross_tab.index)), cross_tab.index)
plt.title("Émotions dominantes par catégorie de tweet", color='#333333')
plt.xlabel("Émotion dominante")
plt.ylabel("Catégorie prédite")
plt.tight_layout()

# Sauvegarde
plt.savefig(visu_dir / "heatmap_emotion_vs_categorie.png", dpi=300)
plt.close()



