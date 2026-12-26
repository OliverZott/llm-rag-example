"""
Step 3: Vectorize example sentences and use vector database to get cosin similarities.

- create qdrant client and collection
- embed sentences and stores as points using document/query task prefixes pairing for nomic -> https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
-
"""

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBED_MODEL = "nomic-embed-text"

sentences = [
    "Velociraptor had feathers on its arms.",
    "Triceratops used its horns for defense.",
    "T. rex had teeth as big as bananas.",
    "Mix flour, sugar and eggs to bake a cake.",
    "The stock market fell sharply today.",
]

# 1. Open db - local, no server needed
client = QdrantClient(path="./qdrant_db")

# 2. Create a "collection" = table of vectors
if client.collection_exists("sentences"):
    client.delete_collection("sentences")

client.create_collection(
    collection_name="sentences",
    vectors_config=VectorParams(size=768, distance=Distance.COSINE),
)


# 3.1 Use Ollama + nomic-embed-textto embed the sentencesand
# using task instruction prefix  for embedding texts as documents
vectors = ollama.embed(
    model=EMBED_MODEL,
    input=["search_document: " + s for s in sentences],
).embeddings

# 3.2 Store each sentence as a "point":
#       id + vector + payload (the orig. text)
client.upsert(
    collection_name="sentences",
    points=[
        PointStruct(id=i, vector=vectors[i], payload={"text": sentences[i]})
        for i in range(len(sentences))
    ],
)


# 4. Search: embed the question, ask quadrant for the top-k closest points
question = "Which dinosaur had feathers?"
query_vector = ollama.embed(
    model=EMBED_MODEL,
    input="search_query: " + question,
).embeddings[0]

response = client.query_points(
    collection_name="sentences",
    query=query_vector,
    limit=5,
)

hits = response.points

for hit in hits:
    print(f"{hit.score:.3f} {hit.payload['text']}")
