
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. Select our pretrained model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

print("Downloading tokenizer...")

# 2. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Downloading pretrained model...")

# 3. Load model onto GPU
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)
model.eval()

print("\nModel loaded successfully!")
print("Device:", model.device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

# 4. Ask the model a question
prompt = "Explain quantum mechanics in simple words."

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# 5. Generate an answer
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=False
    )

answer = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nModel response:")
print(answer)
