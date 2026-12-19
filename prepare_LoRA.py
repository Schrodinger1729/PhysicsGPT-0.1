
import json
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DATASET_PATH = "physics_dataset.jsonl"

print("=" * 50)
print("PHYSICS MODEL - LoRA PREPARATION")
print("=" * 50)

# ==========================================
# 2. VERIFY GPU
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 3. VERIFY DATASET
# ==========================================

records = []

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, 1):
        if not line.strip():
            continue

        record = json.loads(line)

        if "messages" not in record:
            raise ValueError(f"Invalid record at line {line_number}")

        if len(record["messages"]) < 2:
            raise ValueError(f"Incomplete conversation at line {line_number}")

        records.append(record)

print("Dataset examples:", len(records))

if len(records) != 133:
    raise ValueError(
        f"Expected 133 examples, found {len(records)}"
    )

# ==========================================
# 4. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer loaded successfully!")

# ==========================================
# 5. LOAD PRETRAINED MODEL
# ==========================================

print("\nLoading pretrained model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
)

model.to("cuda")

model.config.use_cache = False

print("Pretrained model loaded!")

# ==========================================
# 6. ENABLE GRADIENT CHECKPOINTING
# ==========================================

model.gradient_checkpointing_enable()
model.enable_input_require_grads()

print("Gradient checkpointing enabled!")

# ==========================================
# 7. CONFIGURE LoRA
# ==========================================

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "v_proj"
    ]
)

# ==========================================
# 8. ATTACH LoRA ADAPTERS
# ==========================================

model = get_peft_model(
    model,
    lora_config
)

print("\nLoRA adapters attached successfully!")

model.print_trainable_parameters()

# ==========================================
# 9. VERIFY TRAINABLE PARAMETERS
# ==========================================

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

if trainable_parameters == 0:
    raise RuntimeError("No trainable parameters found!")

print("\nTrainable parameters:", trainable_parameters)

print("\nGPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2),
      "GB")

print("\n" + "=" * 50)
print("LoRA PREPARATION SUCCESSFUL!")
print("NO TRAINING HAS STARTED YET.")
print("=" * 50)
