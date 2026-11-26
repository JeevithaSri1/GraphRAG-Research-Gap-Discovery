import pandas as pd
from collections import Counter

df = pd.read_csv("data-raw/scopus-deep-learning-2019-20.csv")

stopwords = {
    "article",
    "priority journal",
    "human",
    "humans",
    "male",
    "female",
    "nonhuman",
    "controlled study",
    "review",
    "procedure",
    "procedures",
    "method",
    "methods",
    "experimental study",
    "adult",
    "middle aged",
    "human experiment",

    # Biomedical terms to ignore
    "aged",
    "animals",
    "animal",
    "brain",
    "physiology",
    "metabolism",
    "adolescent",
    "young adult",
    "pathology",
    "diagnostic imaging",
    "genetics",
    "major clinical study"
}

counter = Counter()

for keywords in df["Index Keywords"].dropna().head(5000):

    words = [
        k.strip().lower()
        for k in keywords.split(";")
        if k.strip() and k.strip().lower() not in stopwords
    ]

    counter.update(words)

print("\nTop 50 Keywords\n")

for keyword, freq in counter.most_common(50):
    print(f"{keyword:<40} {freq}")