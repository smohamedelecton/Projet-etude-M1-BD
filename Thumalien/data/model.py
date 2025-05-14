import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib  # pour sauvegarder le modèle
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve, auc

# Charger les données nettoyées
df = pd.read_csv("covid_filtered_cleaned_tweets.csv")

# Données et labels
X = df['cleaned_tweet']
y = df['BinaryNumTarget']

# Vectorisation TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X_vect = vectorizer.fit_transform(X)

# Entraînement / test split
X_train, X_test, y_train, y_test = train_test_split(X_vect, y, test_size=0.2, random_state=42)

# Entraîner le modèle
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# Évaluation
y_pred = model.predict(X_test)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Sauvegarder le modèle et le vectorizer
joblib.dump(model, "random_forest_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")


cm = confusion_matrix(y_test, y_pred)
y_proba = model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# Calcul et ajout du score de fiabilité (%)

# Recharger tous les tweets 
df_all = pd.read_csv("covid_filtered_cleaned_tweets.csv")
X_all = df_all['cleaned_tweet']
X_all_vect = vectorizer.transform(X_all)

# Prédire la probabilité d’être véridique (classe 1)
fiabilite = model.predict_proba(X_all_vect)[:, 1]  # classe 1 => "True"

# Ajouter au DataFrame
df_all['fiabilite (%)'] = (fiabilite * 100).round(2)

# Sauvegarder le fichier avec les scores
df_all.to_csv("tweets_with_score_fiability.csv", index=False)

# Aperçu
print(df_all[['cleaned_tweet', 'fiabilite (%)']].head())




# Affichage combiné
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# Matrice de confusion
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fake", "True"], yticklabels=["Fake", "True"], ax=axs[0])
axs[0].set_title("Matrice de Confusion")
axs[0].set_xlabel("Prédiction")
axs[0].set_ylabel("Réalité")

# ROC
axs[1].plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}", color="darkorange")
axs[1].plot([0, 1], [0, 1], 'k--', lw=1)
axs[1].set_xlabel("False Positive Rate")
axs[1].set_ylabel("True Positive Rate")
axs[1].set_title("Courbe ROC")
axs[1].legend(loc="lower right")

plt.tight_layout()
plt.show()


