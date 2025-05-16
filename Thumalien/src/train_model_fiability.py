import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from utils import load_data, save_model

# Charger les données
df = load_data("data/covid_filtered_cleaned_tweets.csv")
X, y = df['cleaned_tweet'], df['BinaryNumTarget']

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english', min_df=2, max_df=0.95)
X_vect = vectorizer.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

# GridSearch
params = {
    'n_estimators': [100, 200],
    'max_depth': [None, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'class_weight': ['balanced']
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), params, scoring='f1_macro', cv=5, n_jobs=-1)
grid.fit(X_train_bal, y_train_bal)
model = grid.best_estimator_

# Évaluation
y_pred = model.predict(X_test)
print("\nBest Parameters:", grid.best_params_)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X_vect, y, cv=cv, scoring='f1_macro')
print(f"\nF1 macro - scores: {scores}")
print(f"F1 macro - mean: {scores.mean():.4f}")

# Sauvegarde
save_model(model, vectorizer, "models/fiability_model.pkl", "models/fiability_vectorizer.pkl")

# Courbes
cm = confusion_matrix(y_test, y_pred)
y_proba = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "True"], yticklabels=["Fake", "True"], ax=axs[0])
axs[0].set_title("Matrice de Confusion")
axs[0].set_xlabel("Prédiction")
axs[0].set_ylabel("Réalité")

axs[1].plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}", color="darkorange")
axs[1].plot([0, 1], [0, 1], 'k--', lw=1)
axs[1].set_title("Courbe ROC")
axs[1].legend(loc="lower right")

plt.tight_layout()
plt.show()


