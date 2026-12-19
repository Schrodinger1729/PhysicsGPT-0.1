
from transformers import AutoTokenizer

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

text = "Quantum mechanics is fascinating."

# Convert text into tokens
tokens = tokenizer.tokenize(text)

# Convert tokens into numerical IDs
token_ids = tokenizer.encode(text)

print("Original text:")
print(text)

print("\nTokens:")
print(tokens)

print("\nToken IDs:")
print(token_ids)

print("\nNumber of tokens:")
print(len(token_ids))

print("\nDecoded text:")
print(tokenizer.decode(token_ids))
