from pathlib import Path
import pandas as pd
from sqlalchemy import (
    create_engine, Column, String, Text, Integer, Float, DateTime
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

# 1. Chaîne de connexion PostgreSQL (ajustez si nécessaire)
DATABASE_URL = "postgresql://postgres:28sUp11ViN25cI01@localhost:5432/thumalien_bd"

# 2. Créer l'objet engine SQLAlchemy
engine = create_engine(DATABASE_URL)
Base = declarative_base()

# 3. Définition de la table 'tweets' (ORM SQLAlchemy)
class Tweet(Base):
    __tablename__ = 'tweets'

    uri                         = Column(String, primary_key=True)
    statement                   = Column(Text)
    tweet                       = Column(Text)
    cleaned_tweet               = Column(Text)
    followers_count             = Column(Integer)
    friends_count               = Column(Integer)
    statuses_count              = Column(Integer)
    listed_count                = Column(Integer)
    replies                     = Column(Integer)
    retweets                    = Column(Integer)
    quotes                      = Column(Integer)
    favourites                  = Column(Integer)
    mentions                    = Column(Integer)
    BinaryNumTarget             = Column(Integer)
    BinaryNumTarget_proba       = Column(Float)
    predicted_category          = Column(String)
    proba_fake_news             = Column(Float)
    proba_info_verifiee         = Column(Float)
    proba_opinion_personnelle   = Column(Float)
    classification_pct          = Column(String)
    fiability_score_str         = Column(String)
    emotion_analysis            = Column(String)
    source_match_str            = Column(String)
    score_suspect               = Column(Float)
    account_fiability_pct_str   = Column(String)
    account_fiability_pct       = Column(Float)
    interaction_suspect_pct_str = Column(String)
    interaction_suspect_pct     = Column(Float)
    covid_trend_comment         = Column(String)
    fiability_score_num         = Column(Float)
    source_match_num            = Column(Float)
    report                      = Column(Text)
    loaded_at                   = Column(DateTime, default=datetime.utcnow)

# 4. Créer la table si elle n’existe pas encore
Base.metadata.create_all(engine)

# 5. Chemin absolu vers votre CSV final
csv_path = Path("../../outputs/bluesky_final_version.csv")
if not csv_path.exists():
    raise FileNotFoundError(f"Le fichier CSV est introuvable : {csv_path}")

# 6. Lecture du CSV (sans on_bad_lines pour ne pas perdre de colonnes)
df = pd.read_csv(
    str(csv_path),
    sep=",",
    engine="python",
    quoting=1,       # csv.QUOTE_MINIMAL
    quotechar='"',
    encoding='utf-8'
)

# 6bis. Vérifions les colonnes chargées
print("Colonnes importées :", df.columns.tolist())

# 7. Fonction utilitaire pour extraire un nombre flottant depuis une chaîne contenant des pourcentages
def extract_numeric(series: pd.Series) -> pd.Series:
    """
    Recherche la première occurrence d'un nombre (entier ou float)
    dans chaque cellule de la série, puis renvoie ce nombre sous forme de float.
    Ex. "Compte suspect : 70% de probabilité" → 70.0
    """
    return series.astype(str).str.extract(r'([\d\.]+)').astype(float)

# 8. Extraction et conversion des colonnes numériques
df['fiability_score_num']       = df['fiability_score_num'].astype(float)   # déjà numérique dans le CSV
df['source_match_num']          = df['source_match_num'].astype(float)      # déjà numérique
df['score_suspect']             = df['score_suspect'].astype(float)         # déjà numérique

# Pour account_fiability(%) et interaction_suspect(%), on extrait le float depuis la chaîne :
df['account_fiability_pct']     = extract_numeric(df['account_fiability(%)'])
df['interaction_suspect_pct']   = extract_numeric(df['interaction_suspect(%)'])

# 9. Renommer les colonnes contenant des espaces ou caractères spéciaux
df = df.rename(columns={
    'proba_Fake news':               'proba_fake_news',
    'proba_Information vérifiée':    'proba_info_verifiee',
    'proba_Opinion personnelle':      'proba_opinion_personnelle',
    'classification(%)':              'classification_pct',
    'fiability_score(%)':             'fiability_score_str',
    'source_match_score(%)':          'source_match_str',
    'account_fiability(%)':           'account_fiability_pct_str',
    'interaction_suspect(%)':         'interaction_suspect_pct_str'
    # Les colonnes 'covid_trend_comment' et 'report' gardent leur nom
})

# 10. Insérer chaque ligne dans PostgreSQL
Session = sessionmaker(bind=engine)
session = Session()

for idx, row in df.iterrows():
    tweet = Tweet(
        uri                         = row.get('uri', f"tweet_{idx}"),
        statement                   = row.get('statement', None),
        tweet                       = row.get('tweet', None),
        cleaned_tweet               = row.get('cleaned_tweet', None),
        followers_count             = int(row['followers_count']) if not pd.isna(row['followers_count']) else None,
        friends_count               = int(row['friends_count']) if not pd.isna(row['friends_count']) else None,
        statuses_count              = int(row['statuses_count']) if not pd.isna(row['statuses_count']) else None,
        listed_count                = int(row['listed_count']) if not pd.isna(row['listed_count']) else None,
        replies                     = int(row['replies']) if not pd.isna(row['replies']) else None,
        retweets                    = int(row['retweets']) if not pd.isna(row['retweets']) else None,
        quotes                      = int(row['quotes']) if not pd.isna(row['quotes']) else None,
        favourites                  = int(row['favourites']) if not pd.isna(row['favourites']) else None,
        mentions                    = int(row['mentions']) if not pd.isna(row['mentions']) else None,
        BinaryNumTarget             = int(row['BinaryNumTarget']) if not pd.isna(row['BinaryNumTarget']) else None,
        BinaryNumTarget_proba       = float(row['BinaryNumTarget_proba']) if not pd.isna(row['BinaryNumTarget_proba']) else None,
        predicted_category          = row.get('predicted_category', None),
        proba_fake_news             = float(row['proba_fake_news']) if not pd.isna(row['proba_fake_news']) else None,
        proba_info_verifiee         = float(row['proba_info_verifiee']) if not pd.isna(row['proba_info_verifiee']) else None,
        proba_opinion_personnelle   = float(row['proba_opinion_personnelle']) if not pd.isna(row['proba_opinion_personnelle']) else None,
        classification_pct          = row.get('classification_pct', None),
        fiability_score_str         = row.get('fiability_score_str', None),
        emotion_analysis            = row.get('emotion_analysis', None),
        source_match_str            = row.get('source_match_str', None),
        score_suspect               = float(row['score_suspect']) if not pd.isna(row['score_suspect']) else None,
        account_fiability_pct_str   = row.get('account_fiability_pct_str', None),
        account_fiability_pct       = float(row['account_fiability_pct']) if not pd.isna(row['account_fiability_pct']) else None,
        interaction_suspect_pct_str = row.get('interaction_suspect_pct_str', None),
        interaction_suspect_pct     = float(row['interaction_suspect_pct']) if not pd.isna(row['interaction_suspect_pct']) else None,
        covid_trend_comment         = row.get('covid_trend_comment', None),
        fiability_score_num         = float(row['fiability_score_num']) if not pd.isna(row['fiability_score_num']) else None,
        source_match_num            = float(row['source_match_num']) if not pd.isna(row['source_match_num']) else None,
        report                      = row.get('report', None)
    )
    session.merge(tweet)

session.commit()
session.close()

print("Import terminé : la table 'tweets' de la base thumalien_db a été remplie.")
