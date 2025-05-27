import pandas as pd

def account_credibility(df):
  
    # Limites pour la normalisation
    max_followers = 1000000
    max_statuses = 100000
    max_retweets = 1000

   
    # Ajouter les colonnes manquantes si besoin
    for col in ['followers_count', 'statuses_count', 'retweets']:
        if col not in df.columns:
            df[col] = 0

    # Nettoyer les colonnes
    df['followers_count'] = pd.to_numeric(df['followers_count'], errors='coerce').fillna(0)
    df['statuses_count'] = pd.to_numeric(df['statuses_count'], errors='coerce').fillna(0)
    df['retweets'] = pd.to_numeric(df['retweets'], errors='coerce').fillna(0)

    # Calcul du score de suspicion

    df['score_suspect'] = (
        (1 - df['followers_count'].clip(upper=max_followers) / max_followers) * 0.3 +  # un peu moins de poids
        (df['statuses_count'].clip(upper=max_statuses) / max_statuses) * 0.3 +      # poids moyen
        (1 - df['retweets'].clip(upper=max_retweets) / max_retweets) * 0.4          # plus de poids pour retweets
    )

    df['score_suspect'] = df['score_suspect'].clip(0, 1).round(2)

    # Formattage
    df['account_fiability(%)'] = df['score_suspect'].apply(
        lambda x: f"Compte suspect : {x * 100:.0f}% de probabilité"
    )

    return df

