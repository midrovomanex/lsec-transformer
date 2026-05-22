"""
Inferencia con Qwen2.5 + adaptador LoRA entrenado.

Uso:
    python src/infer.py "YO AYER HOSPITAL IR MAMÁ ENFERMA"
"""

import os
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "../models/qwen2_5_1_5b_glosa_lora")

SYSTEM_PROMPT = (
    "Eres un modelo especializado en convertir glosas lingüísticas de lengua de señas "
    "a español natural, claro y gramaticalmente correcto. "
    "Responde solo con la oración final en español. "
    "Mantén el significado de la glosa y no inventes información que no esté presente."
)


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    model.config.use_cache = True

    return tokenizer, model


def traducir_glosa(glosa, tokenizer, model):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Convierte esta glosa a español natural:\n{glosa}",
        },
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main():
    glosa = " ".join(sys.argv[1:]).strip()

    if not glosa:
        glosa = "MEDICINA CADA OCHO HORA TOMAR"

    tokenizer, model = load_model()

    print("GLOSA:", glosa)
    print("TEXTO:", traducir_glosa(glosa, tokenizer, model))


if __name__ == "__main__":
    main()