# Remarks

## Model, Ollama, and llama.cpp

The **model** (for example, Qwen) is its architecture plus learned weights. The weights stay fixed during normal chats; chatting does not train the model.

**Ollama** manages local models and provides the app, server, and API. It starts a compatible **runner** to execute a model. **llama.cpp** is an inference engine that Ollama uses for many models, but not necessarily every model. Ollama selects a suitable runner and hardware backend based on the model and system; for example, CUDA can use an NVIDIA GPU.

Generation works one token at a time:

1. Your prompt goes to Ollama, which passes it to a compatible runner.
2. The runner executes the model using its fixed weights. This calculation produces scores (**logits**) for possible next tokens.
3. The runner's decoder uses the scores and sampling settings (such as temperature) to select a token. There isn't a guaranteed "correct" next token; the model predicts likely continuations.
4. The selected token is added to the text, and the runner repeats the calculation until generation ends. Ollama returns the response to your script.

## Sampling

Text generation happens one token at a time. For each next token, the model produces a score (a **logit**) for every token it could generate.

The **inference runtime** is the software that runs the model and handles generation around it: it feeds in the prompt, gets the logits, applies sampling settings, chooses a token, and repeats with that token added to the text.

**Softmax** is a mathematical function. It converts a list of scores into probabilities between 0 and 1 that add up to 1. For example, scores `[2, 1, 0]` become approximately `[67%, 25%, 9%]`. The runtime can then choose a token at random according to those probabilities.

### Common options

- **`temperature`** rescales logits before they are converted to probabilities. Lower values make likely tokens more dominant and output more predictable; higher values give less-likely tokens more chance. `0` typically selects the highest-scoring token rather than sampling. It affects token selection, not the model's knowledge.
- **`top_k`** keeps only the `k` highest-scoring candidates before choosing. A smaller `k` narrows the choices.
- **`top_p`** keeps the smallest set of candidates whose probabilities add up to at least `p`, then chooses from that set. Unlike `top_k`, the number of candidates can vary from token to token.
- **`repeat_penalty`** lowers the chance of reusing tokens that appeared recently. **`repeat_last_n`** sets how much recent text is checked.
- **`seed`** sets the random number generator's starting point, which can help reproduce sampled output with the same model, settings, and runtime.
- **`num_predict`** limits the number of tokens to generate. It controls answer length, not which tokens are preferred.
- **`stop`** provides text sequences that end generation when produced. It is a stopping rule, not a way to rank or sample tokens.

These settings can interact, and runtimes may apply filters in a particular order. For learning, change one setting at a time and compare the output. `think=False` in the example is separate from sampling: it controls Qwen's thinking mode where supported.
