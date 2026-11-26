from neo4j import GraphDatabase
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Retrieve Neo4j credentials securely
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USER = os.getenv("NEO4J_USER")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

# Validate credentials
if not all([NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD]):
    raise ValueError("Neo4j credentials are missing in .env file")

# Connect to Neo4j
driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD)
)

triangles = [
    (
        "Artificial Intelligence",
        "Artificial Neural Network",
        "Machine Learning"
    ),
    (
        "Deep Learning",
        "Artificial Neural Network",
        "Neural Networks"
    )
]

query = """
MERGE (a:Topic {name:$a})
MERGE (b:Topic {name:$b})
MERGE (c:Topic {name:$c})

MERGE (a)-[:RELATED_TO]->(b)
MERGE (b)-[:RELATED_TO]->(c)
MERGE (a)-[:RELATED_TO]->(c)
"""

try:
    with driver.session() as session:

        for a, b, c in triangles:

            session.run(
                query,
                a=a,
                b=b,
                c=c
            )

    print("Research triangles loaded into Neo4j")

finally:
    driver.close()