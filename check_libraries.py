
import torch
import transformers
import datasets
import accelerate
import peft
import trl
import sentencepiece

print("All libraries imported successfully!")

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
