import pandas as pd
import re

# Charger le fichier CSV
df_tweets = pd.read_csv("data/Truth_Seeker_Model_Dataset.csv")

# Garder uniquement les colonnes pertinentes
df_tweets = df_tweets[['tweet', 'BinaryNumTarget']]  # 'tweet' et 'BinaryNumTarget' pour l'entraînement

# Nettoyer les tweets : 
# - Retirer les valeurs manquantes et les doublons
df_tweets.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
df_tweets.drop_duplicates(subset=['tweet'], inplace=True)

# Convertir en minuscules pour uniformiser la détection
df_tweets['tweet'] = df_tweets['tweet'].astype(str).str.lower()

# Fonction de nettoyage
def nettoyer_tweet(tweet):
    # Enlever les mentions (@utilisateur)
    tweet = re.sub(r'@[\w]+', '', tweet)
    
    # Enlever les hashtags, mais garder ceux qui sont liés à COVID-19
    tweet = re.sub(r'#(?!covid|coronavirus|covid19|pandemic|omicron)[\w]+', '', tweet)
    
    # Enlever les URLs
    tweet = re.sub(r'http\S+|www\S+', '', tweet)
    
    # Enlever les caractères spéciaux comme les ponctuations inutiles
    tweet = re.sub(r'[^\w\s]', '', tweet)
    
    # Nettoyer les espaces excédentaires
    tweet = re.sub(r'\s+', ' ', tweet).strip()

    return tweet

# Appliquer le nettoyage sur les tweets
df_tweets['cleaned_tweet'] = df_tweets['tweet'].apply(nettoyer_tweet)

# Filtrer les tweets liés au COVID-19
keyword_covid = ['covid', 'coronavirus', 'covid-19', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_tweets[df_tweets['tweet'].apply(lambda x: any(word in x for word in keyword_covid))]

# Réinitialiser les index pour un DataFrame propre
df_covid.reset_index(drop=True, inplace=True)

# Enregistrer le DataFrame filtré dans un nouveau fichier CSV
df_covid.to_csv("data/covid_filtered_tweets.csv", index=False)

# Afficher combien de tweets liés au COVID-19 il y a
print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")

