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
    "article","priority journal","human","humans",
    "male","female","nonhuman","controlled study",
    "review","procedure","procedures","method",
    "methods","experimental study","adult",
    "middle aged","human experiment",
    "aged","animals","animal","brain",
    "physiology","metabolism","adolescent",
    "young adult","pathology","diagnostic imaging",
    "genetics","major clinical study",
    "algorithm","algorithms","learning",
    "software","computer simulation",
    "models, theoretical","theoretical model",
    "statistical model","biological model"
}

# -----------------------------------
# Build Graph
# -----------------------------------
edge_weights = defaultdict(int)

for keywords in df["Index Keywords"].dropna().head(500):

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

graph = defaultdict(list)

for (u, v), weight in edge_weights.items():

    if weight >= 5:
        graph[u].append((v, weight))
        graph[v].append((u, weight))

# -----------------------------------
# Find Triangles
# -----------------------------------
algorithm = DynamicHeavyLightAlgorithm(
    graph=dict(graph),
    p=1,
    k=10,
    alpha_p=0.8
)

triangles = algorithm.find_top_k_triangles()

# Remove duplicates
unique_triangles = {}

for triangle in triangles:

    key = tuple(sorted(triangle.vertices))

    if key not in unique_triangles:
        unique_triangles[key] = triangle.weight

# -----------------------------------
# Generate Research Gaps
# -----------------------------------
print("\n" + "=" * 70)
print("RESEARCH GAP SUGGESTIONS")
print("=" * 70)

for i, (topics, score) in enumerate(
    sorted(
        unique_triangles.items(),
        key=lambda x: x[1],
        reverse=True
    ),
    start=1
):

    t1, t2, t3 = topics

    print(f"\nResearch Gap #{i}")
    print("-" * 50)

    print("Related Topics:")
    print(f"• {t1}")
    print(f"• {t2}")
    print(f"• {t3}")

    print("\nPotential Research Direction:")
    print(
        f"Investigate advanced applications combining "
        f"{t1}, {t2}, and {t3} to discover emerging "
        f"methods, improve performance, and identify "
        f"under-explored research opportunities."
    )

    print(f"\nCluster Strength Score: {score:.2f}")

print("\nFinished.")