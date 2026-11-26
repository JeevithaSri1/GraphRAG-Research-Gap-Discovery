import pandas as pd
from itertools import combinations
from collections import defaultdict
import importlib.util

# -----------------------------------
# Load Heavy-Light Algorithm
# -----------------------------------
spec = importlib.util.spec_from_file_location(
    "heavylight",
    "HeavyLightEdge-Algorithm.py"
)

heavylight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(heavylight)

DynamicHeavyLightAlgorithm = heavylight.DynamicHeavyLightAlgorithm

# -----------------------------------
# Load Dataset
# -----------------------------------
print("Loading dataset...")

df = pd.read_csv(
    "data-raw/scopus-deep-learning-2019-20.csv"
)

# -----------------------------------
# Stopwords
# -----------------------------------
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
    "major clinical study",
    "algorithm",
    "algorithms",
    "learning",
    "software",
    "computer simulation",
    "models, theoretical",
    "theoretical model",
    "statistical model",
    "biological model"
}

# -----------------------------------
# Build Co-occurrence Graph
# -----------------------------------
print("Building keyword graph...")

edge_weights = defaultdict(int)

# Use 1000 papers
for keywords in df["Index Keywords"].dropna().head(1000):

    words = [
        k.strip().lower()
        for k in keywords.split(";")
        if k.strip()
        and k.strip().lower() not in stopwords
    ]

    words = list(set(words))

    if len(words) > 20:
        continue

    for w1, w2 in combinations(words, 2):
        edge = tuple(sorted((w1, w2)))
        edge_weights[edge] += 1

print("Raw edges:", len(edge_weights))

# -----------------------------------
# Convert Graph
# -----------------------------------
graph = defaultdict(list)

for (u, v), weight in edge_weights.items():

    if weight >= 5:
        graph[u].append((v, weight))
        graph[v].append((u, weight))

print("Vertices:", len(graph))
print("Edges:", sum(len(v) for v in graph.values()) // 2)

# -----------------------------------
# Run Algorithm
# -----------------------------------
print("\nRunning Heavy-Light Algorithm...\n")

algorithm = DynamicHeavyLightAlgorithm(
    graph=dict(graph),
    p=1,
    k=50,
    alpha_p=0.8
)

triangles = algorithm.find_top_k_triangles()

# -----------------------------------
# Remove Duplicates
# -----------------------------------
unique_triangles = {}

for triangle in triangles:

    key = tuple(sorted(triangle.vertices))

    if key not in unique_triangles:
        unique_triangles[key] = triangle.weight

# -----------------------------------
# Print Results
# -----------------------------------
print("=" * 60)
print("UNIQUE RESEARCH TRIANGLES")
print("=" * 60)

for i, (topics, score) in enumerate(
    sorted(
        unique_triangles.items(),
        key=lambda x: x[1],
        reverse=True
    ),
    start=1
):

    print(f"\nTriangle {i}")
    print("-" * 30)

    for topic in topics:
        print("•", topic)

    print(f"\nScore: {score:.2f}")

print("\nFinished.")