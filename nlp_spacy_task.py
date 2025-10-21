# nlp_spacy_task.py
# Task 3: NLP with spaCy - Amazon Product Reviews

import bz2
import spacy
from textblob import TextBlob

# 1️⃣ Load spaCy model
nlp = spacy.load("en_core_web_sm")

# 2️⃣ Function to read a few lines from the dataset
def load_reviews(filename, n=10):
    reviews = []
    with bz2.open(filename, "rt", encoding="utf-8") as file:
        for i, line in enumerate(file):
            if i >= n:
                break
            reviews.append(line.strip())
    return reviews

# 3️⃣ Load 10 reviews for testing
reviews = load_reviews("train.ft.txt.bz2", n=10)

# 4️⃣ Extract text (remove __label__)
clean_reviews = []
for line in reviews:
    parts = line.split(" ", 1)
    label = parts[0]
    text = parts[1] if len(parts) > 1 else ""
    clean_reviews.append((label, text))

# 5️⃣ Perform NER and Sentiment Analysis
print("===== Sample NER and Sentiment Results =====\n")
for label, text in clean_reviews:
    doc = nlp(text)

    # Named Entities (Product Names, Brands, etc.)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Sentiment (using TextBlob)
    blob = TextBlob(text)
    sentiment = "Positive" if blob.sentiment.polarity > 0 else "Negative"

    print(f"Review: {text[:80]}...")
    print(f"Entities: {entities}")
    print(f"Sentiment: {sentiment}")
    print("-" * 80)
