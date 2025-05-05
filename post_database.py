import pandas as pd
from sqlalchemy import create_engine, Column, String, Text, DateTime, Integer, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship

# Connexion à PostgreSQL
engine = create_engine("postgresql://postgres:28sUp11ViN25cI01@localhost:5432/Posts_Thumalien")
Base = declarative_base()

# Table Author
class Author(Base):
    __tablename__ = 'authors'

    author_did = Column(String, primary_key=True)
    author_handle = Column(String, unique=True)
    
    posts = relationship("Post", back_populates="author")

# Table Post
class Post(Base):
    __tablename__ = 'posts'

    uri = Column(String, primary_key=True)
    author_did = Column(String, ForeignKey('authors.author_did'))
    text = Column(Text)
    date = Column(DateTime)
    
    author = relationship("Author", back_populates="posts")

# Créer les tables dans la base
Base.metadata.create_all(engine)

# Charger le CSV nettoyé
df = pd.read_csv("results_COVID-19_filtered.csv")

# Insérer dans la base
Session = sessionmaker(bind=engine)
session = Session()

# Insérer les auteurs
authors_seen = set()
for _, row in df.iterrows():
    if row['author_did'] not in authors_seen:
        author = Author(author_did=row['author_did'], author_handle=row['author_handle'])
        session.merge(author)  # merge = insert ou update
        authors_seen.add(row['author_did'])

# Insérer les posts
for _, row in df.iterrows():
    post = Post(
        uri=row['uri'],
        author_did=row['author_did'],
        text=row['text'],
        date=row['date']
    )
    session.merge(post)

session.commit()
session.close()
