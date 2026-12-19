
import os
import torch

from datasets import load_from_disk

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments
)

from peft import LoraConfig, get_peft_model

from training_config import *


# ==========================================
# 1. ENVIRONMENT CHECK
# ==========================================

os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("=" * 60)
print("PHYSICS AI - FINE-TUNING")
print("=" * 60)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU not detected!")

print("GPU:", torch.cuda.get_device_name(0))

gpu_memory = (
    torch.cuda.get_device_properties(0).total_memory
    / 1024**3
)

print("GPU memory:", round(gpu_memory, 2), "GB")


# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

print("Tokenizer loaded successfully!")


# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("\nLoading processed datasets...")

train_dataset = load_from_disk(TRAIN_DATASET)

validation_dataset = load_from_disk(VALIDATION_DATASET)

print("Training examples:", len(train_dataset))
print("Validation examples:", len(validation_dataset))

required_columns = {
    "input_ids",
    "attention_mask",
    "labels"
}

if not required_columns.issubset(train_dataset.column_names):
    raise ValueError("Invalid training dataset!")

if not required_columns.issubset(validation_dataset.column_names):
    raise ValueError("Invalid validation dataset!")


# Check that every example has response tokens

for name, dataset in [
    ("Training", train_dataset),
    ("Validation", validation_dataset)
]:

    for index, example in enumerate(dataset):

        if not any(label != -100 for label in example["labels"]):
            raise ValueError(
                f"{name} example {index} has no response tokens!"
            )

        if len(example["input_ids"]) > MAX_LENGTH:
            raise ValueError(
                f"{name} example {index} exceeds MAX_LENGTH!"
            )

print("Dataset integrity verified!")


# ==========================================
# 4. LOAD PRETRAINED MODEL
# ==========================================

print("\nLoading pretrained Qwen model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id

print("Pretrained model loaded successfully!")


# ==========================================
# 5. CONFIGURE LORA
# ==========================================

print("\nConfiguring LoRA...")

lora_config = LoraConfig(

    task_type="CAUSAL_LM",

    r=LORA_R,

    lora_alpha=LORA_ALPHA,

    lora_dropout=LORA_DROPOUT,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],

    bias="none"
)

model = get_peft_model(
    model,
    lora_config
)

model.print_trainable_parameters()

# Required for gradient checkpointing with LoRA
model.enable_input_require_grads()

print("LoRA adapters attached successfully!")


# ==========================================
# 6. DATA COLLATOR
# ==========================================

def data_collator(features):

    max_length = max(
        len(feature["input_ids"])
        for feature in features
    )

    input_ids = []
    attention_masks = []
    labels = []

    for feature in features:

        padding_length = (
            max_length - len(feature["input_ids"])
        )

        input_ids.append(
            feature["input_ids"]
            + [tokenizer.pad_token_id] * padding_length
        )

        attention_masks.append(
            feature["attention_mask"]
            + [0] * padding_length
        )

        labels.append(
            feature["labels"]
            + [-100] * padding_length
        )

    return {
        "input_ids": torch.tensor(
            input_ids,
            dtype=torch.long
        ),

        "attention_mask": torch.tensor(
            attention_masks,
            dtype=torch.long
        ),

        "labels": torch.tensor(
            labels,
            dtype=torch.long
        )
    }


# ==========================================
# 7. TRAINING ARGUMENTS
# ==========================================

print("\nConfiguring training arguments...")

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=TRAIN_BATCH_SIZE,

    per_device_eval_batch_size=EVAL_BATCH_SIZE,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

    learning_rate=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY,

    warmup_steps=4,

    optim="adamw_torch",

    fp16=USE_FP16,

    gradient_checkpointing=GRADIENT_CHECKPOINTING,

    gradient_checkpointing_kwargs={
        "use_reentrant": False
    },

    max_grad_norm=MAX_GRAD_NORM,

    lr_scheduler_type="cosine",

    eval_strategy="epoch",

    save_strategy="epoch",

    logging_strategy="steps",

    logging_steps=5,

    save_total_limit=2,

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

    report_to="none",

    remove_unused_columns=False,

    dataloader_num_workers=0,

    seed=SEED
)

print("Training arguments configured!")


# ==========================================
# 8. INITIALIZE TRAINER
# ==========================================

print("\nInitializing Trainer...")

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=validation_dataset,    

    data_collator=data_collator,

    processing_class=tokenizer
)

print("Trainer initialized successfully!")


# ==========================================
# 9. START TRAINING
# ==========================================

print("\n" + "=" * 60)
print("STARTING PHYSICS AI FINE-TUNING")
print("=" * 60)

torch.cuda.reset_peak_memory_stats()

train_result = trainer.train()

print("\nTraining completed!")

print("\nTraining metrics:")
print(train_result.metrics)


# ==========================================
# 10. FINAL EVALUATION
# ==========================================

print("\nEvaluating fine-tuned model...")

evaluation_results = trainer.evaluate()

print("\nEvaluation results:")
print(evaluation_results)


# ==========================================
# 11. SAVE LORA ADAPTER
# ==========================================

print("\nSaving final LoRA adapter...")

trainer.save_model(FINAL_ADAPTER_DIR)

tokenizer.save_pretrained(FINAL_ADAPTER_DIR)

print("Adapter saved successfully!")


# ==========================================
# 12. GPU MEMORY REPORT
# ==========================================

peak_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)

print(
    "\nPeak GPU memory allocated:",
    round(peak_memory, 2),
    "GB"
)


# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("PHYSICS AI FINE-TUNING COMPLETED!")
print("=" * 60)

print("Final adapter:", FINAL_ADAPTER_DIR)

print("Checkpoints:", OUTPUT_DIR)
