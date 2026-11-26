import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("research_topics")

data = collection.get()

print(data["documents"])