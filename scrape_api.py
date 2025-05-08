import requests
import argparse
import sys
import csv

from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0  # pour des résultats reproductibles

def is_english(text):
    """
    Retourne True si langdetect identifie 'text' comme du français.
    """
    try:
        return detect(text) == 'en'
    except:
        # En cas de texte trop court ou autre erreur de détection,
        # on considère que ce n'est pas du français
        return False

# --- Step 1: Log in and obtain a JWT token ---
def login(username, password):
    login_url = "https://bsky.social/xrpc/com.atproto.server.createSession"
    payload = {
        "identifier": username,  # sans le "@"
        "password": password
    }
    headers = {"Content-Type": "application/json"}
    
    response = requests.post(login_url, json=payload, headers=headers)
    if response.status_code != 200:
        print("Login error:", response.status_code, response.text)
        sys.exit(1)
    session_data = response.json()
    access_jwt = session_data.get("accessJwt")
    if not access_jwt:
        print("No access token received.")
        sys.exit(1)
    print("Logged in successfully!")
    return access_jwt

def search_english_posts(jwt, keyword, desired_count=50):
    """
    Retourne `desired_count` posts (au maximum) strictement en français,
    grâce à la pagination (paramètre 'cursor'), tant qu’il en existe.
    """
    search_url = "https://bsky.social/xrpc/app.bsky.feed.searchPosts"
    headers = {"Authorization": f"Bearer {jwt}"}
    
    all_english_posts = []
    cursor = None  # Pour la pagination
    
    while len(all_english_posts) < desired_count:
        # On récupère plus large (p. ex. 100) à chaque requête 
        # pour maximiser nos chances de trouver 50 FR rapidement
        # (50 c’est possible aussi, mais on peut prendre un peu plus).
        params = {
            "q": keyword,
            "limit": 100,   # nombre de posts par page
            "type": "post"
        }
        if cursor:
            params["cursor"] = cursor
        
        resp = requests.get(search_url, headers=headers, params=params)
        if resp.status_code != 200:
            print("Search error:", resp.status_code, resp.text)
            break
        
        data = resp.json()
        if "posts" not in data or not data["posts"]:
            # plus de résultats
            break
        
        posts = data["posts"]
        # Filtrer localement en français
        for post in posts:
            record = post.get("record", {})
            text_content = record.get("text", "")
            if is_english(text_content):
                all_english_posts.append(post)
                # on arrête si on a assez de posts
                if len(all_english_posts) >= desired_count:
                    break
        
        # Vérifier s’il y a un curseur pour la page suivante
        # (on l’observe souvent sous data.get("cursor"), 
        #  mais vérifiez la structure de la réponse JSON si besoin)
        cursor = data.get("cursor")
        if not cursor:
            # plus de pages à explorer
            break
    
    print(f"Found {len(all_english_posts)} English posts (for the keyword '{keyword}').")
    return all_english_posts[:desired_count]

# --- Retrieve repost interactions for a post ---
def get_reposted_by(uri, jwt):
    url = "https://bsky.social/xrpc/app.bsky.feed.getRepostedBy"
    params = {"uri": uri}
    headers = {"Authorization": f"Bearer {jwt}"}
    response = requests.get(url, params=params, headers=headers)
    if response.status_code != 200:
        print(f"Error retrieving repost data for {uri}: {response.status_code} {response.text}")
        return []
    data = response.json()
    return data.get("actors", [])

# --- Retrieve like interactions for a post ---
def get_likes(uri, jwt):
    url = "https://bsky.social/xrpc/app.bsky.feed.getLikes"
    params = {"uri": uri}
    headers = {"Authorization": f"Bearer {jwt}"}
    response = requests.get(url, params=params, headers=headers)
    if response.status_code != 200:
        print(f"Error retrieving like data for {uri}: {response.status_code} {response.text}")
        return []
    data = response.json()
    return data.get("actors", [])

# --- Main script ---
def main():
    # Mot-clé défini en dur
    KEYWORD = "COVID-19"  # <--- Modifiez ici le mot que vous voulez chercher
    DESIRED_COUNT = 50    # <--- Nombre de publications en français souhaité

    parser = argparse.ArgumentParser(
        description="Recherche des posts BlueSky en français pour un mot-clé fixe."
    )
    # On rend le mot de passe et le username paramétrables, si vous voulez en dur, 
    # supprimez l'argument parser et mettez des valeurs fixes.
    parser.add_argument("--username", default="studentuser.bsky.social", help="BlueSky username (sans '@')")
    parser.add_argument("--password", default="123456", help="BlueSky password")
    args = parser.parse_args()
    
    # 1) Connexion : récupération du JWT
    jwt = login(args.username, args.password)
    
    # 2) Recherche des posts en français (via pagination)
    posts = search_english_posts(jwt, KEYWORD, DESIRED_COUNT)
    if not posts:
        print(f"Aucun post en anglais trouvé pour '{KEYWORD}'")
        sys.exit(0)
    
    # 3) Sauvegarde des posts dans un CSV
    posts_csv = f"results_{KEYWORD}.csv"
    post_fieldnames = [
        "uri",
        "cid",
        "author_did",
        "author_handle",
        "author_displayName",
        "author_avatar",
        "post_createdAt",
        "text",
        "replyCount",
        "repostCount",
        "likeCount",
        "quoteCount",
        "indexedAt"
    ]
    
    with open(posts_csv, "w", newline='', encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=post_fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for post in posts:
            row = {}
            row["uri"] = post.get("uri")
            row["cid"] = post.get("cid")
            
            author = post.get("author", {})
            row["author_did"] = author.get("did")
            row["author_handle"] = author.get("handle")
            row["author_displayName"] = author.get("displayName")
            row["author_avatar"] = author.get("avatar")
            
            record = post.get("record", {})
            row["post_createdAt"] = record.get("createdAt")
            
            text_content = record.get("text", "")
            row["text"] = text_content.replace("\n", " ").replace("\r", " ")
            
            row["replyCount"] = post.get("replyCount")
            row["repostCount"] = post.get("repostCount")
            row["likeCount"] = post.get("likeCount")
            row["quoteCount"] = post.get("quoteCount")
            row["indexedAt"] = post.get("indexedAt")
            
            writer.writerow(row)
    
    print(f"{len(posts)} posts enregistrés dans {posts_csv}.")
    
    # 4) Récupération & sauvegarde des reposts et likes pour chaque post
    reposts_csv = f"reposts_{KEYWORD}.csv"
    likes_csv = f"likes_{KEYWORD}.csv"
    
    reposts_fieldnames = ["post_uri", "actor_did", "actor_handle", "repost_time"]
    likes_fieldnames = ["post_uri", "actor_did", "actor_handle", "like_time"]
    
    with open(reposts_csv, "w", newline='', encoding="utf-8") as rep_file, \
         open(likes_csv, "w", newline='', encoding="utf-8") as like_file:
        
        rep_writer = csv.DictWriter(rep_file, fieldnames=reposts_fieldnames, quoting=csv.QUOTE_ALL)
        like_writer = csv.DictWriter(like_file, fieldnames=likes_fieldnames, quoting=csv.QUOTE_ALL)
        
        rep_writer.writeheader()
        like_writer.writeheader()
        
        for post in posts:
            post_uri = post.get("uri")
            if not post_uri:
                continue
            
            # --- Reposts ---
            reposts = get_reposted_by(post_uri, jwt)
            for actor in reposts:
                rep_row = {
                    "post_uri": post_uri,
                    "actor_did": actor.get("did"),
                    "actor_handle": actor.get("handle"),
                    "repost_time": actor.get("indexedAt")
                }
                rep_writer.writerow(rep_row)
            
            # --- Likes ---
            likers = get_likes(post_uri, jwt)
            for actor in likers:
                like_row = {
                    "post_uri": post_uri,
                    "actor_did": actor.get("did"),
                    "actor_handle": actor.get("handle"),
                    "like_time": actor.get("indexedAt")
                }
                like_writer.writerow(like_row)
    
    print(f"Reposts enregistrés dans {reposts_csv}")
    print(f"Likes enregistrés dans {likes_csv}")

if __name__ == "__main__":
    main()
