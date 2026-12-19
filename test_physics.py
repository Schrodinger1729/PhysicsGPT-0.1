
import torch
import gc

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "physics_lora_final"

print("=" * 60)
print("PHYSICS AI - MODEL EVALUATION")
print("=" * 60)

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

questions = [
    "Explain Newton's second law of motion with its mathematical equation.",
    "What is the physical meaning of the Heisenberg uncertainty principle?",
    "A body of mass 2 kg accelerates at 3 m/s^2. Calculate the force.",
    "Explain the difference between kinetic energy and potential energy."
]

def generate_answer(model, question):
    messages = [
        {
            "role": "system",
            "content": "You are a precise physics tutor. Give scientifically accurate explanations."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )
    inputs = inputs.to(model.device)
    if isinstance(inputs, dict) or hasattr(inputs, "input_ids"):
        inputs = inputs["input_ids"]

    with torch.inference_mode():
        outputs = model.generate(
            inputs,
            max_new_tokens=180,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id
        )

    answer_tokens = outputs[0][inputs.shape[-1]:]

    return tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True
    )


print("\nLoading BASE MODEL...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto",
    use_kernels=False
)

base_model.eval()

print("\nLoading FINE-TUNED ADAPTER...")

fine_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

fine_model.eval()

print("\nModels loaded successfully!")

for i, question in enumerate(questions, 1):

    print("\n" + "=" * 60)
    print(f"QUESTION {i}: {question}")
    print("=" * 60)

    answer = generate_answer(fine_model, question)

    print("\nFINE-TUNED PHYSICS AI ANSWER:")
    print(answer)

print("\n" + "=" * 60)
print("PHYSICS AI TESTING COMPLETED!")
print("=" * 60)
