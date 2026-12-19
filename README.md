# PhysicsGPT-0.1

PhysicsGPT is a domain-specific language model developed for physics-related question answering. It is built on `Qwen/Qwen2.5-0.5B-Instruct` and fine-tuned using Low-Rank Adaptation (LoRA) to improve its performance on physics-focused tasks.

The project implements an end-to-end pipeline covering dataset preparation, model fine-tuning, performance evaluation, and interactive inference.

Technical Specifications**

- Base Model:** `Qwen/Qwen2.5-0.5B-Instruct`
- Fine-tuning Method:** LoRA (Low-Rank Adaptation)
- LoRA Rank (r):** 16
- LoRA Alpha:** 32
- LoRA Dropout:** 0.05
- Inference Framework:** Gradio

Project Architecture.......Okay so Here we are! 

Training and Data Preparatio

Includes dataset preprocessing, formatting, tokenization, baseline inference, and LoRA-based fine-tuning workflows.

**Model Evaluation**

Contains evaluation scripts for comparing the base model against the fine-tuned PhysicsGPT model, enabling qualitative assessment of improvements in physics-related responses.

**Inference Interface**

Provides a locally hosted Gradio web interface for interactive question answering using the fine-tuned model.

**Model Repository**

The trained LoRA adapter is published on Hugging Face Hub:

[SchrodingerJAG/PhysicsGPT-0.1](https://huggingface.co/SchrodingerJAG/PhysicsGPT-0.1)

**Version Control and Asset Management**

Large model weights, intermediate training checkpoints, virtual environments (`ai-env`), and raw datasets are excluded from version control through `.gitignore` to maintain a lightweight and reproducible repository.
