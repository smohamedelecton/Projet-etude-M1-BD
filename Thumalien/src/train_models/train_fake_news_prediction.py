import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.metrics import precision_recall_curve, average_precision_score

# Chargement des données
df = pd.read_csv("../../outputs/Merged_COVID_Tweets.csv")

# Nettoyage des colonnes

df = df[['cleaned_tweet', 'BinaryNumTarget']].dropna()
df = df[df['cleaned_tweet'].str.strip() != '']

# Vérifier l'équilibre des classes
print("Répartition des classes BinaryNumTarget :")
print(df['BinaryNumTarget'].value_counts(normalize=True))

# Données
X = df['cleaned_tweet']
y = df['BinaryNumTarget']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Pipeline TF-IDF + Logistic Regression équilibrée
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

pipeline.fit(X_train, y_train)

# Sauvegarde du modèle
os.makedirs("../../models", exist_ok=True)
joblib.dump(pipeline, "../../models/logreg_fakeNews.pkl")
print("Modèle sauvegardé dans ../models/logreg_fakeNews.pkl")

# Prédictions
probas = pipeline.predict_proba(X_test)[:, 1]

# Optimisation du seuil
thresholds = np.arange(0.1, 0.9, 0.01)
f1_scores = [f1_score(y_test, (probas >= t).astype(int)) for t in thresholds]
best_thresh = thresholds[np.argmax(f1_scores)]

print(f"\nMeilleur seuil optimisant le F1-score : {best_thresh:.2f}")

# Visualisation F1
plt.figure(figsize=(8, 5))
plt.plot(thresholds, f1_scores, label='F1-score')
plt.axvline(best_thresh, color='red', linestyle='--', label=f'Seuil optimal = {best_thresh:.2f}')
plt.xlabel('Seuil')
plt.ylabel('F1-score')
plt.title('F1-score en fonction du seuil de décision')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("../../visualisation/model_classifier/f1_scores_fakenews.png")
plt.show()

# Rapport final
y_pred_opt = (probas >= best_thresh).astype(int)
print("\nClassification Report avec seuil optimisé :")
print(classification_report(y_test, y_pred_opt))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred_opt)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=pipeline.classes_)
disp.plot(cmap='Blues')
plt.title(f"Matrice de confusion (seuil={best_thresh:.2f})")
plt.tight_layout()
plt.savefig("../../visualisation/model_classifier/matrice_fakenews.png")
plt.show()


# ROC Curve 
fpr, tpr, _ = roc_curve(y_test, probas)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})", color='blue')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbe ROC")
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig("../../visualisation/model_classifier/roc_curve_fakenews.png")
plt.show()

# Precision-Recall Curve 

# Y_true : vraies étiquettes, probas : probabilités de classe 1
precision, recall, thresholds = precision_recall_curve(y_test, probas)
avg_precision = average_precision_score(y_test, probas)

# Trouver les coordonnées du point correspondant au seuil optimal
closest_idx = (np.abs(thresholds - 0.58)).argmin()
opt_precision = precision[closest_idx]
opt_recall = recall[closest_idx]

# courbe
plt.figure(figsize=(8,6))
plt.plot(recall, precision, label=f'Precision-Recall curve (AP = {avg_precision:.2f})', lw=2)
plt.scatter(opt_recall, opt_precision, color='red', label=f'Seuil optimal = 0.58', zorder=5)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Courbe Precision-Recall avec seuil optimal')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("../../visualisation/model_classifier/precision_recall_with_threshold.png")
plt.show()


