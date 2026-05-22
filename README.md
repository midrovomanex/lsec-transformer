# Laboratorio Qwen2.5-7B-Instruct + QLoRA
## Tarea: glosa lingüística -> español natural

Este laboratorio entrena un adaptador LoRA/QLoRA sobre `Qwen/Qwen2.5-7B-Instruct` para transformar la salida de un reconocedor de señas en glosa lingüística a texto natural en español.

## 1. Requisitos recomendados

- Python 3.10 o 3.11
- GPU NVIDIA con CUDA
- VRAM recomendada:
  - 16 GB: posible con batch pequeño
  - 24 GB: recomendado
- RAM: 32 GB o más
- Sistema recomendado: Linux o Windows con WSL2
- IDE: PyCharm
- Notebook: Jupyter

Si tu GPU tiene poca memoria, cambia el modelo a:

```bash
set MODEL_NAME=Qwen/Qwen2.5-3B-Instruct
```

En Linux/macOS:

```bash
export MODEL_NAME=Qwen/Qwen2.5-3B-Instruct
```

## 2. Crear entorno virtual

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / WSL2

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Verificar GPU

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Sin GPU CUDA")
```

## 4. Dataset

El archivo de ejemplo está en:

```text
data/glosa_train.jsonl
```

Cada línea debe tener este formato:

```json
{"glosa":"YO AYER HOSPITAL IR MAMÁ ENFERMA","texto":"Ayer fui al hospital porque mi mamá estaba enferma."}
```

Para mejores resultados, reemplaza el dataset de ejemplo con tus pares reales:

```text
glosa reconocida -> español natural corregido
```

Cantidad recomendada:

- Prueba técnica: 100 a 300 ejemplos
- Prototipo aceptable: 1.000 a 3.000 ejemplos
- Mejor calidad: 5.000 a 20.000 ejemplos

## 5. Entrenar

```bash
python src/train.py
```

El adaptador LoRA se guardará en:

```text
outputs/qwen2_5_7b_glosa_lora
```

## 6. Inferencia

```bash
python src/infer.py "YO AYER HOSPITAL IR MAMÁ ENFERMA"
```

Salida esperada:

```text
Ayer fui al hospital porque mi mamá estaba enferma.
```

## 7. Evaluación

```bash
python src/evaluate_glosa.py
```

Esto mostrará glosa, referencia y predicción. Si `evaluate` y `rouge-score` están correctamente instalados, calculará ROUGE.

## 8. Uso en PyCharm

1. Abre esta carpeta como proyecto.
2. Selecciona el intérprete `.venv`.
3. Ejecuta `src/train.py`.
4. Ejecuta `src/infer.py` con una glosa como argumento.

## 9. Uso en Jupyter Notebook

Abre:

```text
notebooks/01_finetune_qwen25_qlora_glosa.ipynb
```

Ejecuta las celdas en orden.

## 10. Qué hace QLoRA

QLoRA mantiene el modelo base cuantizado en 4 bits y entrena solo adaptadores LoRA pequeños. Esto reduce el consumo de memoria y hace viable el ajuste local de modelos grandes.

## 11. Variables de entorno útiles

Cambiar modelo base:

```bash
export MODEL_NAME=Qwen/Qwen2.5-3B-Instruct
```

Cambiar ruta de salida:

```bash
export OUTPUT_DIR=outputs/mi_modelo_glosa_lora
```

Cambiar archivo de entrenamiento:

```bash
export TRAIN_FILE=data/mi_dataset.jsonl
```

En Windows PowerShell usa `$env:VARIABLE = "valor"`.

## 12. Recomendación práctica

Primero prueba con pocos ejemplos y, si tu GPU es limitada, con `Qwen/Qwen2.5-3B-Instruct`. Cuando todo funcione, cambia a `Qwen/Qwen2.5-7B-Instruct` y usa tu dataset completo.
