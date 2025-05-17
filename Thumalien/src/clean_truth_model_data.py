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
cols_to_keep = ['author', 'tweet', 'statement', 'target', 'BinaryNumTarget','3_label_majority_answer']

# Fonction de nettoyage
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

def classifier_categorie(row):
    # Si la vérité n’est pas renseignée ou la majorité des labels dit "Unrelated"
    if pd.isna(row['BinaryNumTarget']) or row['3_label_majority_answer'] == 'Unrelated':
        return 'Opinion personnelle'
    elif row['BinaryNumTarget'] == 0:
        return 'Fake news'
    elif row['BinaryNumTarget'] == 1:
        return 'Information vérifiée'
    else:
        return 'Opinion personnelle'

# Lecture en chunks
chunks = []
chunksize = 10000
print("Nettoyage des tweets de Truth_Seeker_Model_Dataset.csv...")

for i, chunk in enumerate(pd.read_csv("data/Truth_Seeker_Model_Dataset.csv", usecols=cols_to_keep, chunksize=chunksize)):
    print(f"Chunk {i+1} en traitement...")

    # Nettoyer NA et doublons
    chunk.dropna(subset=['tweet', 'BinaryNumTarget'], inplace=True)
    chunk.drop_duplicates(subset=['tweet'], inplace=True)

    # Nettoyer les tweets
    chunk['cleaned_tweet'] = chunk['tweet'].apply(nettoyer_et_lemmatizer)

    # Supprimer les lignes avec tweet vide après nettoyage
    chunk = chunk[chunk['cleaned_tweet'].str.strip() != '']

    # Appliquer la classification
    chunk['categoriy'] = chunk.apply(classifier_categorie, axis=1)

    chunks.append(chunk)

# Fusion finale
df_tweets_cleaned = pd.concat(chunks, ignore_index=True)
print(f"Nombre total de tweets nettoyés : {len(df_tweets_cleaned)}")

# Supprimer les doublons après nettoyage
df_tweets_cleaned.drop_duplicates(subset=['cleaned_tweet'], inplace=True)
df_tweets_cleaned.reset_index(drop=True, inplace=True)

# Filtrer les tweets COVID
keywords_covid = ['covid', 'coronavirus', 'covid19', 'pandemic', 'sars-cov-2', 'omicron']
df_covid = df_tweets_cleaned[df_tweets_cleaned['cleaned_tweet'].apply(lambda x: any(word in x for word in keywords_covid))]
df_covid.reset_index(drop=True, inplace=True)

print(f"Nombre de tweets liés au COVID-19 : {len(df_covid)}")



# Sauvegarde
df_covid.to_csv("covid_filtered_cleaned_tweets.csv", index=False)
print("Fichier sauvegardé sous : covid_filtered_cleaned_tweets.csv")





