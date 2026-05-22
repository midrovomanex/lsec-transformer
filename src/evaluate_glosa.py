"""
Evaluación simple del modelo usando archivo JSONL con glosa/texto.
Calcula ROUGE si está instalado y muestra predicciones.

Uso:
    python src/evaluate_glosa.py
"""

import os
import json
from infer import load_model, traducir_glosa

EVAL_FILE = os.getenv("EVAL_FILE", "data/glosa_eval.jsonl")


def main():
    tokenizer, model = load_model()

    rows = []
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    predictions = []
    references = []

    for row in rows:
        pred = traducir_glosa(row["glosa"], tokenizer, model)
        predictions.append(pred)
        references.append(row["texto"])
        print("=" * 80)
        print("GLOSA:     ", row["glosa"])
        print("ESPERADO:  ", row["texto"])
        print("PREDICHO:  ", pred)

    try:
        import evaluate
        rouge = evaluate.load("rouge")
        scores = rouge.compute(predictions=predictions, references=references)
        print("\nROUGE:", scores)
    except Exception as e:
        print("\nNo se pudo calcular ROUGE. Instala evaluate y rouge-score.")
        print("Detalle:", e)


if __name__ == "__main__":
    main()
