import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords

# Télécharger les stopwords si nécessaire
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Charger le modèle SpaCy
nlp = spacy.load("en_core_web_sm")

# Charger le fichier CSV
print("Chargement du fichier CSV...")
df_tweets = pd.read_csv("Truth_Seeker_Model_Dataset.csv")

# Afficher quelques infos sur les données
print(f"Dimensions initiales du fichier : {df_tweets.shape}")
print(f"Colonnes du fichier : {df_tweets.columns.tolist()}")

# Garder uniquement les colonnes pertinentes
df_tweets = df_tweets[['tweet', 'BinaryNumTarget']]

# Nettoyer les valeurs manquantes et doublons
print("Nettoyage des valeurs manquantes et doublons...")
df_tweets.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
df_tweets.drop_duplicates(subset=['tweet'], inplace=True)

# Afficher le nombre de lignes après nettoyage
print(f"Nombre de lignes après nettoyage : {len(df_tweets)}")

# Convertir en minuscules
df_tweets['tweet'] = df_tweets['tweet'].astype(str).str.lower()

# Fonction de nettoyage avancée
def nettoyer_et_lemmatizer(tweet):
    tweet = re.sub(r'@[\w]+', '', tweet)  # Mentions
    tweet = re.sub(r'#(?!covid|coronavirus|covid19|pandemic|omicron)[\w]+', '', tweet)  # Hashtags
    tweet = re.sub(r'http\S+|www\S+', '', tweet)  # URLs
    tweet = re.sub(r'[^\w\s]', '', tweet)  # Ponctuation
    tweet = re.sub(r'\s+', ' ', tweet).strip()

    # Lemmatisation avec SpaCy
    doc = nlp(tweet)
    tokens = [token.lemma_ for token in doc if token.lemma_ not in stop_words and token.is_alpha]
    return ' '.join(tokens)

# Initialisation de la colonne 'cleaned_tweet'
df_tweets['cleaned_tweet'] = ""

# Appliquer le nettoyage avancé par chunk 
chunksize = 10000  # Nombre de lignes à traiter par morceau
chunks = []  # Liste pour stocker les morceaux traités

print("Début du nettoyage des tweets...")
for i, chunk in enumerate(pd.read_csv("Truth_Seeker_Model_Dataset.csv", chunksize=chunksize)):
    print(f"Traitement du chunk {i+1}...")
    
    # Garder uniquement les colonnes pertinentes
    chunk = chunk[['tweet', 'BinaryNumTarget']]
    
    # Nettoyer les valeurs manquantes et doublons
    chunk.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
    chunk.drop_duplicates(subset=['tweet'], inplace=True)
    
    # Appliquer le nettoyage
    chunk['cleaned_tweet'] = chunk['tweet'].apply(nettoyer_et_lemmatizer)
    
    # Ajouter le chunk traité à la liste
    chunks.append(chunk)

# Concatenate les morceaux après traitement
df_tweets = pd.concat(chunks, ignore_index=True)

# Afficher les dimensions après traitement
print(f"Nombre total de tweets après nettoyage : {len(df_tweets)}")

# Filtrer les tweets liés au COVID-19
print("Filtrage des tweets liés au COVID-19...")
keyword_covid = ['covid', 'coronavirus', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_tweets[df_tweets['cleaned_tweet'].apply(lambda x: any(word in x for word in keyword_covid))]

# Réinitialiser les index
df_covid.reset_index(drop=True, inplace=True)

# Sauvegarder les tweets filtrés
print("Sauvegarde des tweets filtrés...")
df_covid.to_csv("covid_filtered_cleaned_tweets.csv", index=False)

# Afficher le résultat
print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")



