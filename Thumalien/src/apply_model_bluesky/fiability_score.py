import pandas as pd

def fiability_scores(df, classes):
    weights = {
        'Vérifié': 1.0,
        'Opinion personnelle': 0.4,
        'Fake news': 0.0
    }

    df['fiability_score(%)'] = 0
    for cls, weight in weights.items():
        col_name = f'proba_{cls}'
        if col_name in df.columns:
            df['fiability_score(%)'] += df[col_name] * weight

    # Critères supplémentaires
    max_followers = 1_000_000
    max_retweets = 1000

    df['followers_norm'] = df['followers_count'].clip(upper=max_followers) / max_followers
    df['retweets_norm'] = df['retweets'].clip(upper=max_retweets) / max_retweets

    df['fiability_score(%)'] += df['followers_norm'] * 0.1
    df['fiability_score(%)'] += df['retweets_norm'] * 0.05

    df['fiability_score(%)'] = df['fiability_score(%)'] * 100
    df['fiability_score(%)'] = df['fiability_score(%)'].clip(0, 100)
    df['fiability_score(%)'] = 'Le score de fiabilite est ' + df['fiability_score(%)'].round(1).astype(str) + '%'

    # Nettoyer colonnes temporaires
    df.drop(['followers_norm', 'retweets_norm'], axis=1, inplace=True)

    return df



