import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from collections import defaultdict

print("Loading dataset...")

df = pd.read_csv(
    "data-raw/scopus-deep-learning-2019-20.csv"
)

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

print("Building graph...")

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

G = nx.Graph()

for (u, v), weight in edge_weights.items():

    if weight >= 5:
        G.add_edge(u, v, weight=weight)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

# Top 30 strongest edges
top_edges = sorted(
    G.edges(data=True),
    key=lambda x: x[2]["weight"],
    reverse=True
)[:30]

H = nx.Graph()

for u, v, data in top_edges:
    H.add_edge(u, v, weight=data["weight"])

plt.figure(figsize=(14, 10))

pos = nx.spring_layout(H, seed=42)

nx.draw_networkx_nodes(
    H,
    pos,
    node_size=2500
)

nx.draw_networkx_labels(
    H,
    pos,
    font_size=8
)

nx.draw_networkx_edges(
    H,
    pos,
    width=2
)

edge_labels = {
    (u, v): data["weight"]
    for u, v, data in H.edges(data=True)
}

nx.draw_networkx_edge_labels(
    H,
    pos,
    edge_labels=edge_labels,
    font_size=7
)

plt.title(
    "Research Keyword Co-occurrence Graph",
    fontsize=16
)

plt.axis("off")

plt.savefig(
    "research_graph.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nGraph saved as research_graph.png")