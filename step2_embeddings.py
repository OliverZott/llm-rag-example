"""Step 1: Turn sentences into vectors and measure which one are asimilar in meaning."""

import math

import ollama

# MODEL = "qwen3.5:4b"

# messages = [
#     # System prompt: sets the role / behavior of the model
#     {
#         "role": "system",
#         "content": "You are a paleontology expert. Answer in 2-3 sentences.",
#     },
#     # User prompt: the actual question
#     {"role": "user", "content": "How big was a Tyrannosaurus rex?"},
# ]

# # stream=True -> get the answer token by token (like ChatGPT typing)
# stream = ollama.chat(
#     model=MODEL,
#     messages=messages,
#     stream=True,
#     think=True,  # Qwen can "think" first; off = faster, shorter
#     options={"temperature": 0.7},  # 0 = deterministic, higher = more creative
# )

# for chunk in stream:
#     print(chunk.message.content, end="", flush=True)
# print()


sentences = [
    "Velociraptor had feathers on its arms.",
    "Triceratops used its horns for defense.",
    "T. rex had teeth as big as bananas.",
    "Mix flour, sugar and eggs to bake a cake.",
    "The stock market fell sharply today.",
]

response = ollama.embed(model="nomic-embed-text", input=sentences)

embeddings = response.embeddings

for embedding in embeddings:
    print(f"Length of embedding: {len(embedding)}")
    print(f"First 5 numbers of embedding: {embedding[:5]}")

for sentence, embedding in zip(sentences, embeddings):
    print(f"{sentence!r}: {embedding[:5]}")



def cosin_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions do not match")

    dim = len(a)

    numerator = 0
    for i in range(dim):
        numerator += a[i] * b[i]

    denominator = 0
    factor_1 = 0
    factor_2 = 0

    for i in range(dim):
        factor_1 += a[i] ** 2
        factor_2 += b[i] ** 2

    denominator = math.sqrt(factor_1) * math.sqrt(factor_2)

    return numerator / denominator


for i in range(len(sentences)):
    for j in range(i+1, len(sentences)):
        similarity = cosin_similarity(embeddings[i], embeddings[j])
        print(f"Cosine similarity between '{sentences[i]}' and '{sentences[j]}': {similarity}")
