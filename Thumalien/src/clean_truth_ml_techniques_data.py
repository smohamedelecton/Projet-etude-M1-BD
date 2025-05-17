import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords

# Téléchargement des stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Chargement du modèle spaCy
nlp = spacy.load("en_core_web_sm")

# Colonnes à lire depuis le CSV
cols_features = [
    'statement', 'BinaryNumTarget', 'tweet',
    'followers_count', 'friends_count', 'statuses_count',
    'listed_count', 'replies', 'retweets', 'BotScoreBinary',
    'cred', 'quotes', 'favourites', 'mentions'
]

# Fonction de nettoyage + lemmatisation
def nettoyer_et_lemmatizer(tweet):
    tweet = str(tweet).lower()
    tweet = re.sub(r'@[\w]+', '', tweet)
    tweet = re.sub(r'#(?!covid|coronavirus|covid19|pandemic|omicron)[\w]+', '', tweet, flags=re.IGNORECASE)
    tweet = re.sub(r'http\S+|www\S+', '', tweet)
    tweet = re.sub(r'[^\w\s]', '', tweet)
    tweet = re.sub(r'\s+', ' ', tweet).strip()
    doc = nlp(tweet)
    tokens = [token.lemma_ for token in doc if token.is_alpha and token.lemma_.lower() not in stop_words]
    return ' '.join(tokens)

# Fonction de classification en catégories
def classifier_categorie(row):
    if pd.isna(row['BinaryNumTarget']):
        return 'Opinion personnelle'
    elif row['BinaryNumTarget'] == 0:
        return 'Fake news'
    elif row['BinaryNumTarget'] == 1:
        return 'Information vérifiée'
    else:
        return 'Opinion personnelle'

# Lecture par chunk pour mémoire optimisée
chunks = []
chunksize = 10000

for i, chunk in enumerate(pd.read_csv("data/Features_For_Traditional_ML_Techniques.csv", usecols=cols_features, chunksize=chunksize)):
    print(f"Traitement chunk {i+1}")

    chunk.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
    chunk.drop_duplicates(subset=['tweet'], inplace=True)

    chunk['tweet_clean'] = chunk['tweet'].str.lower().str.strip()
    chunk['cleaned_tweet'] = chunk['tweet'].apply(nettoyer_et_lemmatizer)
    chunk = chunk[chunk['cleaned_tweet'].str.strip() != '']

    chunk['category'] = chunk.apply(classifier_categorie, axis=1)

    chunks.append(chunk)

# Concaténation finale
df_features_cleaned = pd.concat(chunks, ignore_index=True)

# Supprimer les doublons sur le tweet nettoyé
df_features_cleaned.drop_duplicates(subset=['cleaned_tweet'], inplace=True)
df_features_cleaned.reset_index(drop=True, inplace=True)

# Filtrer les tweets COVID
keywords_covid = ['covid', 'coronavirus', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_features_cleaned[df_features_cleaned['cleaned_tweet'].apply(lambda x: any(word in x for word in keywords_covid))]
df_covid.reset_index(drop=True, inplace=True)

print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")



print(f"Nombre total de tweets nettoyés uniques : {len(df_features_cleaned)}")

# Sauvegarde du fichier nettoyé
df_features_cleaned.to_csv("covid_features_Cleaned.csv", index=False)
print("Fichier sauvegardé sous : covid_features_Cleaned.csv")


