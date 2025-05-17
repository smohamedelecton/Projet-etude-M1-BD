import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Chargement des données
df = pd.read_csv("../outputs/Merged_COVID_Tweets.csv")

if 'BinaryNumTarget_model' in df.columns:
    df.rename(columns={'BinaryNumTarget_model': 'BinaryNumTarget'}, inplace=True)

if 'cleaned_tweet_model' in df.columns:
    df.rename(columns={'cleaned_tweet_model': 'cleaned_tweet'}, inplace=True)

df = df[['cleaned_tweet', 'BinaryNumTarget']].dropna()
df = df[df['cleaned_tweet'].str.strip() != '']

X = df['cleaned_tweet']
y = df['BinaryNumTarget']

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Pipeline TF-IDF + Logistic Regression
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])
pipeline.fit(X_train, y_train)

# Prédictions probabilistes
probas = pipeline.predict_proba(X_test)[:, 1]  # Probabilité de la classe 1

# Recherche du meilleur seuil pour maximiser le F1-score
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = []
for thresh in thresholds:
    preds = (probas >= thresh).astype(int)
    score = f1_score(y_test, preds)
    f1_scores.append(score)

best_thresh = thresholds[np.argmax(f1_scores)]
print(f"Meilleur seuil optimisant le F1-score : {best_thresh:.2f}")

# Prédictions finales avec le meilleur seuil
y_pred_opt = (probas >= best_thresh).astype(int)

# Rapport de classification
print("Classification Report avec seuil optimisé :")
print(classification_report(y_test, y_pred_opt))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred_opt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
disp.plot(cmap='Blues')
plt.title(f"Matrice de confusion (seuil={best_thresh:.2f})")
plt.tight_layout()
plt.savefig("../visualisation/model_classifier/prediction_threshold.png")
plt.show()



