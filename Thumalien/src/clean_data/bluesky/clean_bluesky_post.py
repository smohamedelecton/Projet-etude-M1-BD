import pandas as pd
import re
import spacy
import nltk
from nltk.corpus import stopwords

# Téléchargement des stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Chargement du modèle SpaCy
nlp = spacy.load("en_core_web_sm")

# Nettoyage + lemmatisation
def nettoyer_et_lemmatizer(text):
    text = str(text).lower()
    text = re.sub(r'@[\w]+', '', text)  # Enlève mentions
    text = re.sub(r'#(?!covid|coronavirus|covid19|pandemic|omicron)[\w]+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'http\S+|www\S+', '', text)  # Enlève les URLs
    text = re.sub(r'[^\w\s]', '', text)  # Enlève ponctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Nettoyage des espaces
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.is_alpha and token.lemma_.lower() not in stop_words]
    return ' '.join(tokens)

# Extraction des mentions
def extract_mentions(text):
    return ' '.join(re.findall(r'@[\w]+', str(text)))

# Lecture des données brutes récupérées depuis Bluesky
df = pd.read_csv("../../../outputs/raw_bluesky_posts_COVID.csv")

# Renommer les colonnes pour correspondre aux noms attendus par ton pipeline
df.rename(columns={
    "author_followersCount": "followers_count",
    "author_followsCount": "friends_count",
    "author_postsCount": "statuses_count",
    "author_listedCount": "listed_count",
    "replyCount": "replies",
    "repostCount": "retweets",
    "quoteCount": "quotes",
    "likeCount": "favourites",
    "text": "tweet"
}, inplace=True)

# Nettoyage et enrichissement
df["cleaned_tweet"] = df["tweet"].apply(nettoyer_et_lemmatizer)
df["mentions"] = df["tweet"].apply(extract_mentions)

# Nettoyage : suppression des vides et doublons
df.dropna(subset=["cleaned_tweet"], inplace=True)
df = df[df["cleaned_tweet"].str.strip() != ""]
df.drop_duplicates(subset=["cleaned_tweet"], inplace=True)

df["statement"] = df["tweet"]

# Colonnes de sortie à conserver
features_cols = [
    "statement","tweet", "cleaned_tweet",
    "followers_count", "friends_count", "statuses_count",
    "listed_count", "replies", "retweets", "quotes", "favourites", "mentions"
]

# Remplissage avec 0 pour les champs manquants si besoin
for col in features_cols:
    if col not in df.columns:
        df[col] = 0

# Sauvegarde
df[features_cols].to_csv("../../../outputs/bluesky_cleaned.csv", index=False)
print(f"{len(df)} posts nettoyés et sauvegardés sous bluesky_cleaned.csv")


