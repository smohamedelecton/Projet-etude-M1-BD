import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import joblib
import os
# Chargement des données fusionnées
df = pd.read_csv("../../outputs/Merged_COVID_Tweets.csv")
# Normalisation colonne texte
if 'cleaned_tweet_model' in df.columns:
    df.rename(columns={'cleaned_tweet_model': 'cleaned_tweet'}, inplace=True)
# Garder uniquement lignes avec texte et catégorie non vides
df = df[['cleaned_tweet', 'category'] + [
    'followers_count', 'friends_count', 'statuses_count', 'listed_count',
    'mentions', 'quotes', 'replies', 'retweets', 'favourites'
]].dropna(subset=['cleaned_tweet', 'category'])
# ✅ Fusionner les classes faibles
df['category'] = df['category'].replace({'Satire': 'Opinion personnelle'})
# Définir les features texte et numériques
features_text = 'cleaned_tweet'
features_num = [
    'followers_count', 'friends_count', 'statuses_count', 'listed_count',
    'mentions', 'quotes', 'replies', 'retweets', 'favourites'
]
# Séparation des données
X = df[[features_text] + features_num]
y = df['category']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
# Préprocessing : TF-IDF pour texte + StandardScaler pour numériques
preprocessor = ColumnTransformer([
    ('tfidf', TfidfVectorizer(
        max_features=10000, ngram_range=(1, 2),
        min_df=5, max_df=0.8, stop_words='english'
    ), 'cleaned_tweet'),
    ('num', StandardScaler(), features_num)
])
# Pipeline complet
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(random_state=42, class_weight='balanced'))
])
# Grille d'hyperparamètres
param_grid = {
    'clf__n_estimators': [300],
    'clf__max_depth': [None, 50],
    'clf__min_samples_split': [2, 5],
    'clf__min_samples_leaf': [1, 2],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
# Grid Search
grid_search = GridSearchCV(
    pipeline, param_grid,
    cv=cv, scoring='f1_weighted',
    n_jobs=-1, verbose=2
)
# Entraînement
grid_search.fit(X_train, y_train)
# Meilleurs paramètres
print("Meilleurs hyperparamètres :", grid_search.best_params_)
# Prédiction
y_pred = grid_search.predict(X_test)
# Évaluation
print("\nClassification Report :")
print(classification_report(y_test, y_pred))
# Matrice de confusion
cm = confusion_matrix(y_test, y_pred, labels=grid_search.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=grid_search.classes_)
disp.plot(cmap='Blues')
plt.title("Matrice de confusion")
plt.tight_layout()
plt.savefig("../../visualisation/model_classifier/confusion_matrix_rf_fusion.png")
plt.close()
# Sauvegarde du modèle
os.makedirs("../../models", exist_ok=True)
joblib.dump(grid_search.best_estimator_, "../../models/rf_classifier_fusion.pkl")
print("Modèle sauvegardé sous ../models/rf_classifier_fusion.pkl")
print("Matrice enregistrée sous ../visualisation/model_classifier/confusion_matrix_rf_fusion.png")

















