
import torch
import gc

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "physics_lora_final"

print("=" * 65)
print("BASE MODEL vs FINE-TUNED PHYSICS AI")
print("=" * 65)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Questions not copied from the training examples
questions = [
    "Explain Newton's second law of motion.",
    "What is the physical meaning of the Heisenberg uncertainty principle?",
    "A body of mass 5 kg accelerates at 4 m/s^2. Calculate the force.",
    "Derive the formula for kinetic energy.",
    "Explain the difference between electric field and electric potential.",
    "What is the physical significance of the Schrodinger equation?",
    "Explain conservation of mechanical energy with an example."
]


def generate_answer(model, question):

    messages = [
        {
            "role": "system",
            "content": "You are a precise physics tutor. Give scientifically accurate and clear explanations."
        },
        {
            "role": "user",
            "content": question
        }
    ]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    if hasattr(encoded, "input_ids"):
        input_ids = encoded.input_ids
    elif isinstance(encoded, dict):
        input_ids = encoded["input_ids"]
    else:
        input_ids = encoded

    input_ids = input_ids.to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=200,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id
        )

    answer_tokens = outputs[0, input_ids.shape[-1]:]

    return tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True
    )


# --------------------------------------------------
# PART 1: BASE MODEL
# --------------------------------------------------

print("\nLoading BASE MODEL...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

base_model.eval()

base_answers = []

for i, question in enumerate(questions, 1):

    print(f"\nBASE MODEL - QUESTION {i}")
    print(question)

    answer = generate_answer(base_model, question)
    base_answers.append(answer)

    print("ANSWER:", answer)


# Release base model memory
del base_model
gc.collect()
torch.cuda.empty_cache()


# --------------------------------------------------
# PART 2: FINE-TUNED MODEL
# --------------------------------------------------

print("\nLoading FINE-TUNED MODEL...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
    device_map="auto"
)

fine_model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

fine_model.eval()

fine_answers = []

for i, question in enumerate(questions, 1):

    print(f"\nFINE-TUNED MODEL - QUESTION {i}")
    print(question)

    answer = generate_answer(fine_model, question)
    fine_answers.append(answer)

    print("ANSWER:", answer)


# --------------------------------------------------
# PART 3: SAVE RESULTS
# --------------------------------------------------

with open("model_comparison.txt", "w", encoding="utf-8") as f:

    for i, question in enumerate(questions):

        f.write(f"\nQUESTION {i+1}: {question}\n")

        f.write("\nBASE MODEL:\n")
        f.write(base_answers[i] + "\n")

        f.write("\nFINE-TUNED MODEL:\n")
        f.write(fine_answers[i] + "\n")

        f.write("\n" + "=" * 65 + "\n")


print("\n" + "=" * 65)
print("MODEL COMPARISON COMPLETED!")
print("Results saved in model_comparison.txt")
print("=" * 65)
