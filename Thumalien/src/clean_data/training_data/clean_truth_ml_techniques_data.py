import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords

# Télécharger les stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Charger SpaCy
nlp = spacy.load("en_core_web_sm")

# Colonnes à conserver
cols_features = [
    'statement', 'BinaryNumTarget', 'tweet',
    'followers_count', 'friends_count', 'statuses_count',
    'listed_count', 'replies', 'retweets', 'quotes', 'favourites', 'mentions'
]

# Expressions pour heuristiques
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

# Classification à 4 classes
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

# Traitement par chunk
chunks = []
chunksize = 10000

print("Traitement du fichier Features_For_Traditional_ML_Techniques.csv...")

for i, chunk in enumerate(pd.read_csv("../../../data/Features_For_Traditional_ML_Techniques.csv", usecols=cols_features, chunksize=chunksize)):
    print(f"Chunk {i+1} en traitement...")

    chunk.dropna(subset=['tweet'], inplace=True)
    chunk.drop_duplicates(subset=['tweet'], inplace=True)

    chunk['cleaned_tweet'] = chunk['tweet'].apply(nettoyer_et_lemmatizer)
    chunk = chunk[chunk['cleaned_tweet'].str.strip() != '']

    chunk['category'] = chunk.apply(classifier_categorie_4_classes, axis=1)

    chunks.append(chunk)

# Concaténation des chunks
df_features_cleaned = pd.concat(chunks, ignore_index=True)

# Suppression des doublons sur le tweet nettoyé
df_features_cleaned.drop_duplicates(subset=['cleaned_tweet'], inplace=True)
df_features_cleaned.reset_index(drop=True, inplace=True)

# Filtrage COVID
keywords_covid = ['covid', 'coronavirus', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_features_cleaned[df_features_cleaned['cleaned_tweet'].apply(lambda x: any(word in x for word in keywords_covid))]
df_covid.reset_index(drop=True, inplace=True)

# Sauvegarde
df_covid.to_csv("../../../outputs/covid_filtered_cleaned_features.csv", index=False)
print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")
print("Fichier sauvegardé sous : ../outputs/covid_features_cleaned.csv")



