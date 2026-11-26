import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("research_topics")

results = collection.query(
    query_texts=["cybersecurity"],
    n_results=5
)

print(results["documents"][0])