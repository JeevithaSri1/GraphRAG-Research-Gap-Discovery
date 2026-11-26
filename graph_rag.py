import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_collection(
    "research_topics"
)

query = "Explainable Deep Learning"

results = collection.query(
    query_texts=[query],
    n_results=3
)

print("\nQuery:")
print(query)

print("\nRelevant Topics:")

for doc in results["documents"][0]:
    print("-", doc)