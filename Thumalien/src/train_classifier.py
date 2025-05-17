import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import joblib
import os

# Chargement des données
df = pd.read_csv("../outputs/Merged_COVID_Tweets.csv")

if 'cleaned_tweet_model' in df.columns:
    df.rename(columns={'cleaned_tweet_model': 'cleaned_tweet'}, inplace=True)

df = df[['cleaned_tweet', 'categoriy']].dropna()
df = df[df['cleaned_tweet'].str.strip() != '']

# Undersampling manuel
min_count = df['categoriy'].value_counts().min()
df_balanced = df.groupby('categoriy').sample(n=min_count, random_state=42)

# Séparation des variables
X = df_balanced['cleaned_tweet']
y = df_balanced['categoriy']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Pipeline TF-IDF + LogisticRegression
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])
pipeline.fit(X_train, y_train)

# Évaluation
y_pred = pipeline.predict(X_test)
print("Classification Report :")
print(classification_report(y_test, y_pred))
print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))

# Visualisation 
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Répartition
sns.countplot(x=y_test, palette=['salmon', 'skyblue'], ax=axes[0])
axes[0].set_title("Répartition équilibrée dans le jeu de test")
axes[0].set_xlabel("Catégorie")
axes[0].set_ylabel("Nombre d'exemples")

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
disp.plot(ax=axes[1], cmap='Blues', values_format='d')
axes[1].set_title("Matrice de confusion")

plt.tight_layout()
plt.savefig("../visualisation/model_classifier/classifier.png")
plt.close()

# Sauvegarde modèle
os.makedirs("../models", exist_ok=True)
joblib.dump(pipeline, "../models/logreg_classifier_balanced.pkl")

print("Modèle équilibré sauvegardé.")
print("Visualisation enregistrée dans : ../visualisation/model_classifier/classifier.png")





