
# ==========================================
# PHYSICS AI - TRAINING CONFIGURATION
# ==========================================

# Base model
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Processed datasets
TRAIN_DATASET = "physics_train"
VALIDATION_DATASET = "physics_validation"

# Output directories
OUTPUT_DIR = "physics_lora_checkpoints"
FINAL_ADAPTER_DIR = "physics_lora_final"

# Training hyperparameters
NUM_EPOCHS = 5
LEARNING_RATE = 2e-4

TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1

GRADIENT_ACCUMULATION_STEPS = 8

# LoRA configuration
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# GPU settings
USE_FP16 = True
GRADIENT_CHECKPOINTING = True

# Optimization
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0

# Dataset settings
MAX_LENGTH = 512
SEED = 42

print("Physics AI training configuration loaded!")
    