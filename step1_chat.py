"""
Step 1: Talk to the local LLM via Ollama.

Try different options: e.g. Temperature
"""

import ollama

MODEL = "qwen3.5:9b"

messages = [
    # System prompt: sets the role / behavior of the model
    {
        "role": "system",
        "content": "You are a paleontology expert. Answer in 2-3 sentences.",
    },
    # User prompt: the actual question
    {
        "role": "user",
        "content": "How big was a Quetzalcoatlus and could it flap it's wings?",
    },
]

stream = ollama.chat(
    model=MODEL,
    messages=messages,
    stream=True,  # true: get the answer token by token (like ChatGPT typing)
    think=False,  # Qwen can "think" first; off = faster, shorter
    options={"temperature": 0.4},  # 0 = deterministic, higher = more creative
)

for chunk in stream:
    print(chunk.message.content, end="", flush=True)
