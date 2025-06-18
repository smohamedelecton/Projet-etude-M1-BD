import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords

# Télécharger les stopwords si besoin
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Charger SpaCy
nlp = spacy.load("en_core_web_sm")

# Colonnes utiles 
cols_to_keep = ['author', 'tweet', 'statement', 'BinaryNumTarget']

# Expressions typiques pour opinion et satire
OPINION_KEYWORDS = [
    "i think", "i believe", "in my opinion", "imo", "to me", "i feel",
    "we should", "my view", "my take", "i don't think", "from my perspective"
]

SATIRE_KEYWORDS = [
    "totally legit", "inject bleach", "sure jan", "yeah right", "of course",
    "100% effective", "best cure ever", "trust me bro", "sarcasm", "lol sure",
    "just drink bleach", "reptilian overlords", "5g microchip", "flat earth",
    "chemtrails", "lizard people", "obviously fake", "i'm not saying it's aliens but"
]

# Nettoyage + lemmatisation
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

# Détection heuristique
def detect_opinion(tweet):
    tweet = tweet.lower()
    return any(phrase in tweet for phrase in OPINION_KEYWORDS)

def detect_satire(tweet):
    tweet = tweet.lower()
    return any(phrase in tweet for phrase in SATIRE_KEYWORDS)

# Classification en 4 classes
def classifier_categorie_4_classes(row):
    tweet = str(row['tweet'])
    if detect_satire(tweet):
        return 'Satire'
    elif detect_opinion(tweet):
        return 'Opinion personnelle'
    elif pd.isna(row['BinaryNumTarget']):
        return 'Opinion personnelle'
    elif row['BinaryNumTarget'] == 1:
        return 'Information vérifiée'
    elif row['BinaryNumTarget'] == 0:
        return 'Fake news'
    else:
        return 'Opinion personnelle'

# Lecture en chunks
chunks = []
chunksize = 10000
print("Nettoyage des tweets de Truth_Seeker_Model_Dataset.csv...")

for i, chunk in enumerate(pd.read_csv("../../../data/Truth_Seeker_Model_Dataset.csv", usecols=cols_to_keep, chunksize=chunksize)):
    print(f"Chunk {i+1} en traitement...")

    chunk.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
    chunk.drop_duplicates(subset=['tweet'], inplace=True)

    chunk['cleaned_tweet'] = chunk['tweet'].apply(nettoyer_et_lemmatizer)
    chunk = chunk[chunk['cleaned_tweet'].str.strip() != '']

    chunk['category'] = chunk.apply(classifier_categorie_4_classes, axis=1)

    chunks.append(chunk)

# Fusion finale
df_tweets_cleaned = pd.concat(chunks, ignore_index=True)
print(f"Nombre total de tweets nettoyés : {len(df_tweets_cleaned)}")

# Supprimer les doublons après nettoyage
df_tweets_cleaned.drop_duplicates(subset=['cleaned_tweet'], inplace=True)
df_tweets_cleaned.reset_index(drop=True, inplace=True)

# Filtrage COVID
keywords_covid = ['covid', 'coronavirus', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_tweets_cleaned[df_tweets_cleaned['cleaned_tweet'].apply(lambda x: any(word in x for word in keywords_covid))]
df_covid.reset_index(drop=True, inplace=True)

print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")

# Sauvegarde
df_covid.to_csv("../../../outputs/covid_filtered_cleaned_tweets.csv", index=False)
print("Fichier sauvegardé sous : covid_filtered_cleaned_tweets.csv")







