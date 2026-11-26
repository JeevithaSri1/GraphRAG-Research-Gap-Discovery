import chromadb

topics = [
    "Machine Learning",
    "Deep Learning",
    "Artificial Intelligence",
    "Cybersecurity",
    "Network Security",
    "Cloud Computing",
    "Computer Vision",
    "Natural Language Processing",
    "Quantum Computing",
    "Blockchain",
    "Internet of Things",
    "Robotics",
    "Big Data Analytics",
    "Data Mining",
    "Explainable AI",
    "Edge Computing",
    "Digital Forensics",
    "Intrusion Detection",
    "Cryptography",
    "Threat Intelligence"
]

client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection("research_topics")
except:
    pass

collection = client.create_collection("research_topics")

collection.add(
    documents=topics,
    ids=[str(i) for i in range(len(topics))]
)

print("Topics stored in ChromaDB")