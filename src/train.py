"""
Entrenamiento Qwen2.5 con QLoRA para glosa -> español natural.

Uso:
    python src/train.py

Recomendado para GPU de 8 GB:
    Qwen/Qwen2.5-3B-Instruct

Antes:
    pip install -r requirements.txt
"""

import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig


# Para RTX 3070 Ti Laptop 8 GB, usar 3B por defecto.
# Para entrenar en una GPU de 16 GB o 24 GB, cambiar a:
# "Qwen/Qwen2.5-7B-Instruct"

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
TRAIN_FILE = os.getenv("TRAIN_FILE", "../data/glosa_train.jsonl")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "../models/qwen2_5_1_5b_glosa_lora")

SYSTEM_PROMPT = (
    "Eres un modelo especializado en convertir glosas lingüísticas de lengua de señas "
    "a español natural, claro y gramaticalmente correcto. "
    "Responde solo con la oración final en español. "
    "Mantén el significado de la glosa y no inventes información que no esté presente."
)


def check_cuda():
    print("CUDA disponible:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "Memoria total GB:",
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        )


def main():
    check_cuda()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.float16

    offload_dir = "offload"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    max_memory = {
        0: "6GiB",
        "cpu": "24GiB",
    }

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
        trust_remote_code=True,
    )

    model.config.use_cache = False

    dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")

    def format_example(example):
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"Convierte esta glosa a español natural:\n{example['glosa']}",
            },
            {
                "role": "assistant",
                "content": example["texto"],
            },
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        if tokenizer.eos_token and not text.endswith(tokenizer.eos_token):
            text += tokenizer.eos_token

        return {"text": text}

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_length=256,

        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,

        learning_rate=5e-5,
        logging_steps=1,
        save_steps=20,
        save_total_limit=2,

        bf16=False,
        fp16=False,

        optim="paged_adamw_8bit",
        report_to="none",

        gradient_checkpointing=True,
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Adaptador LoRA guardado en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()