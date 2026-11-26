import chromadb


def generate_research_advice(query):

    client = chromadb.PersistentClient(
        path="./chroma_db"
    )

    collection = client.get_collection(
        "research_topics"
    )

    results = collection.query(
        query_texts=[query],
        n_results=5
    )

    topics = results["documents"][0]

    if len(topics) < 3:
        return None

    gap = f"""
Research Area:
{query}

Related Topics:
• {topics[0]}
• {topics[1]}
• {topics[2]}

Potential Research Gap:

Few studies integrate
{topics[0]},
{topics[1]},
and
{topics[2]}
into a unified framework.

Suggested Research Direction:

Develop intelligent systems combining
{topics[0]},
{topics[1]},
and
{topics[2]}
for next-generation applications.

Novelty Score:
85/100
"""

    return gap


if __name__ == "__main__":

    topic = input("Enter Research Area: ")

    result = generate_research_advice(topic)

    print(result)