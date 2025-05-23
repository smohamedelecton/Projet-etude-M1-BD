def account_interaction(df):

    # Seuils max utilisés pour normaliser
    max_retweets = 1000
    max_replies = 500
    max_favourites = 5000

    # Normalisation
    df['retweets_norm'] = df['retweets'].clip(upper=max_retweets) / max_retweets
    df['replies_norm'] = df['replies'].clip(upper=max_replies) / max_replies
    df['favourites_norm'] = df['favourites'].clip(upper=max_favourites) / max_favourites

    # - Beaucoup de retweets mais peu de replies ou de likes → suspect
    # - Ratio retweets élevé / autres interactions faibles = amplification
    score = (
        0.6 * df['retweets_norm'] - 
        0.2 * df['replies_norm'] -
        0.2 * df['favourites_norm']
    )

    # Recentrer entre 0 et 1
    score = score.clip(lower=0, upper=1)
    df['interaction_suspect(%)'] = (score * 100).round(1).astype(str) + '%'

    # Nettoyage
    df.drop(columns=['retweets_norm', 'replies_norm', 'favourites_norm'], inplace=True)

    return df
