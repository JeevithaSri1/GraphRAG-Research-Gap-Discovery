import pandas as pd
from itertools import combinations
from collections import defaultdict

# Load dataset
df = pd.read_csv("data-raw/scopus-deep-learning-2019-20.csv")

# Common non-research keywords to ignore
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
    "procedures",
    "method",
    "methods",
    "procedure",
    "experimental study",
    "major clinical study",
    "letter",
    "editorial",
    "comparative study",
    "retrospective study",
    "prospective study",
    "animal",
    "animals",
    "mouse",
    "mice",
    "rat",
    "rats"
}

# Store edge weights
graph = defaultdict(int)

# Process first 1000 papers for testing
for keywords in df["Index Keywords"].dropna().head(1000):

    words = [
        k.strip().lower()
        for k in keywords.split(";")
        if k.strip() and k.strip().lower() not in stopwords
    ]

    # Remove duplicates inside same paper
    words = list(set(words))

    # Create co-occurrence pairs
    for w1, w2 in combinations(words, 2):
        edge = tuple(sorted((w1, w2)))
        graph[edge] += 1

print("=" * 60)
print("Keyword Co-occurrence Graph Statistics")
print("=" * 60)

print(f"Number of unique edges: {len(graph)}")

print("\nTop 20 Keyword Pairs\n")

for edge, weight in sorted(
    graph.items(),
    key=lambda x: x[1],
    reverse=True
)[:20]:
    print(f"{edge[0]}  <-->  {edge[1]}   :   {weight}")