# DeepSeek-R1 (8B) Medical Fine-Tuning 🩺🤖

A repository demonstrating end-to-end fine-tuning of **DeepSeek-R1-Distill-Llama-8B** using **Unsloth**, **LoRA (PEFT)**, and **Hugging Face TRL** on a specialized **Medical Chain-of-Thought (COT)** dataset.

---

## 📌 Project Overview

This project focuses on fine-tuning the DeepSeek-R1 reasoning model to improve its clinical knowledge and diagnostic reasoning capability. By leveraging **Unsloth's 2x faster training and inference pipeline**, memory efficiency is maximized, allowing training to run smoothly on free-tier GPU hardware (Google Colab T4).

* **Base Model:** `DeepSeek-R1-Distill-Llama-8B`
* **Fine-Tuning Method:** Low-Rank Adaptation (LoRA / PEFT)
* **Optimization Framework:** Unsloth (4-bit quantization, fast execution)
* **Trainer:** Hugging Face `SFTTrainer` (TRL)
* **Experiment Tracking:** Weights & Biases (WandB)
* **Domain:** Clinical Diagnostics & Medical COT Reasoning

---

## 🛠️ Key Features

- **Chain-of-Thought Reasoning:** Instructs the model to generate explicit `<think>...</think>` internal reasoning steps before outputting final medical conclusions.
- **Memory Optimized:** Utilizes 4-bit quantization and 8-bit AdamW optimizers (`optim="adamw_8bit"`) to minimize VRAM footprint.
- **WandB Tracking:** Real-time monitoring of training loss, learning rate decay, and GPU memory usage.
- **Fast Inference:** Accelerated post-fine-tuning inference using `FastLanguageModel.for_inference()`.

---

## ⚙️ Technical Specifications & Hyperparameters

| Parameter | Value |
| :--- | :--- |
| **Batch Size (per device)** | 2 |
| **Gradient Accumulation** | 4 |
| **Learning Rate** | `2e-4` |
| **LR Scheduler** | Linear |
| **Max Steps** | 60 |
| **LoRA Rank ($r$)** | 16 |
| **LoRA Alpha ($\\alpha$)** | 16 |
| **Optimizer** | `adamw_8bit` |
| **Precision** | `fp16` / `bf16` auto-detected |

---

## 🚀 How to Run

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/azizullahnaik/Fine-Tuning-DeepSeek-R1-Reasoning-Model-.git
   cd Fine-Tuning-DeepSeek-R1-Reasoning-Model-
   ```

2. **Install Dependencies:**
   ```bash
   pip install --no-deps unsloth "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
   pip install --no-deps xformers "trl<0.9.0" peft accelerate bitsandbytes wandb
   ```

3. **Execute Notebook:**
   Open `Fine_Tuning_DeepSeek_R1_(Reasoning_Model).ipynb` in Google Colab (with T4 GPU runtime enabled) and execute all cells.

---

## 📈 Results & Inference Sample

```text
User Question:
"A 61-year-old woman with a long history of involuntary urine loss during activities 
like coughing or sneezing but no leakage at night undergoes a gynecological exam 
and Q-tip test. What would cystometry most likely reveal?"

Model Output:
<think>
The patient presents with symptoms characteristic of Stress Urinary Incontinence (SUI)...
- Normal bladder capacity
- Absence of involuntary detrusor contractions
- Normal residual volume
</think>
```

---

## 📄 License & Acknowledgments

- Built using [Unsloth AI](https://github.com/unslothai/unsloth) framework.
- Base model weights provided by DeepSeek AI via Hugging Face.
