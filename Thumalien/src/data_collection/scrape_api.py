import requests
import argparse
import sys
import csv
import os  # permet de lire les variables d'environnement
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

def is_english(text):
    try:
        return detect(text) == 'en'
    except:
        return False

def login(username, password):
    login_url = "https://bsky.social/xrpc/com.atproto.server.createSession"
    payload = {"identifier": username, "password": password}
    headers = {"Content-Type": "application/json"}
    
    response = requests.post(login_url, json=payload, headers=headers)
    if response.status_code != 200:
        print("Login error:", response.status_code, response.text)
        sys.exit(1)
    print("Logged in successfully!")
    return response.json().get("accessJwt")

def search_english_posts(jwt, keyword, desired_count=50):
    url = "https://bsky.social/xrpc/app.bsky.feed.searchPosts"
    headers = {"Authorization": f"Bearer {jwt}"}
    all_posts = []
    cursor = None

    while len(all_posts) < desired_count:
        params = {"q": keyword, "limit": 100}
        if cursor:
            params["cursor"] = cursor
        
        resp = requests.get(url, headers=headers, params=params)
        if resp.status_code != 200:
            print("Search error:", resp.status_code, resp.text)
            break

        data = resp.json()
        posts = data.get("posts", [])
        for post in posts:
            text = post.get("record", {}).get("text", "")
            reply_count = post.get("replyCount", 0)
            like_count = post.get("likeCount", 0)
            repost_count = post.get("repostCount", 0)
            quote_count = post.get("quoteCount", 0)

            if is_english(text) and (reply_count > 0 or like_count > 0 or repost_count > 0 or quote_count > 0):
                all_posts.append(post)
                if len(all_posts) >= desired_count:
                    break
        cursor = data.get("cursor")
        if not cursor:
            break

    print(f"Found {len(all_posts)} English posts with interactions.")
    return all_posts[:desired_count]

def main():
    parser = argparse.ArgumentParser()
    # Identifiants lus dans les variables d'environnement (jamais écrits dans le code)
    parser.add_argument("--username", default=os.getenv("BSKY_USERNAME"))
    parser.add_argument("--password", default=os.getenv("BSKY_PASSWORD"))
    parser.add_argument("--keyword", default="COVID")
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()

    # Arrête le script si l'identifiant ou le mot de passe n'est pas défini
    if not args.username or not args.password:
        print("Identifiants manquants : définissez BSKY_USERNAME et BSKY_PASSWORD")
        sys.exit(1)

    jwt = login(args.username, args.password)
    posts = search_english_posts(jwt, args.keyword, args.count)

    filename = f"../../outputs/raw_bluesky_posts_{args.keyword}.csv"
    fieldnames = [
        "post_id", "author_handle", "author_displayName", "author_followersCount",
        "author_followsCount", "author_postsCount", "author_listedCount",
        "text", "replyCount", "repostCount", "quoteCount", "likeCount",
        "createdAt"
    ]

    with open(filename, "w", newline='', encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()

        for post in posts:
            record = post.get("record", {})
            author = post.get("author", {})
            row = {
                "post_id": post.get("uri", ""),
                "author_handle": author.get("handle", ""),
                "author_displayName": author.get("displayName", ""),
                "author_followersCount": author.get("followersCount", 0),
                "author_followsCount": author.get("followsCount", 0),
                "author_postsCount": author.get("postsCount", 0),
                "author_listedCount": author.get("listedCount", 0),
                "text": record.get("text", "").replace("\n", " ").replace("\r", " "),
                "replyCount": post.get("replyCount", 0),
                "repostCount": post.get("repostCount", 0),
                "quoteCount": post.get("quoteCount", 0),
                "likeCount": post.get("likeCount", 0),
                "createdAt": post.get("indexedAt", "")
            }
            writer.writerow(row)

    print(f"Saved {len(posts)} posts to {filename}")

if __name__ == "__main__":
    main()


