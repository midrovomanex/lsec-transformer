"""
Fusiona el adaptador LoRA con el modelo base.
Advertencia: requiere más memoria y guardará un modelo completo.

Uso:
    python src/merge_adapter.py
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "outputs/qwen2_5_7b_glosa_lora")
MERGED_OUTPUT = os.getenv("MERGED_OUTPUT", "outputs/qwen2_5_7b_glosa_merged")


def main():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    model = model.merge_and_unload()

    model.save_pretrained(MERGED_OUTPUT, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_OUTPUT)

    print(f"Modelo fusionado guardado en: {MERGED_OUTPUT}")


if __name__ == "__main__":
    main()
