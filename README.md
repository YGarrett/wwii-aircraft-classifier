# Clasificador en Tiempo Real de Aeronaves Icónicas de la WWII

## 1. Problema y usuario
Los museos de aviación, archivos históricos y creadores de contenido documental manejan miles de fotografías y horas de video de la Segunda Guerra Mundial sin catalogar. Identificar manualmente el modelo exacto de una aeronave requiere especialistas en historia aeronáutica.

Este sistema ofrece una herramienta de visión por computadora en tiempo real dirigida a **curadores de museos, archivistas y educadores**, capaz de clasificar automáticamente 30 modelos icónicos de aeronaves de la WWII a partir de video continuo o cámara web.

## 2. Integrantes
* **Yohance Garrett López** — Código: `224164481`

## 3. Conjunto de datos
Se utiliza el dataset público **Iconic WWII Aircraft Images-Classification** (Kaggle), compuesto por imágenes RGB estandarizadas de `224×224×3` píxeles en formato JPG distribuidas en **30 clases**:
* **Entrenamiento:** 7,317 imágenes
* **Validación:** 150 imágenes (5 por clase)
* **Prueba:** 150 imágenes (5 por clase)

Para más detalles sobre licencias, distribución de clases y sesgos, consultar el [Datasheet completo](docs/datasheet.md) y las instrucciones de descarga en [data/README.md](data/README.md).

## 4. Arquitectura y justificación
*[Entrada 224x224x3] -> [Backbone Preentrenado (Fine-Tuning)] -> [Global Avg Pooling] -> [Dropout] -> [Capa Densa (30 clases)] -> [Predicción + Confianza]*

**Justificación:** Se comparará **[Arquitectura A, ej. EfficientNet-B0 / MobileNetV3]** frente a **[Arquitectura B, ej. ResNet50]** evaluando exactitud (F1-macro), tamaño del modelo y latencia en CPU (FPS) para garantizar ejecución fluida en tiempo real.

## 5. Resultados principales
*(Se completará al finalizar la Fase 3 y 4).*

| Modelo | Accuracy (Test) | F1-Macro (Test) | Parámetros | Latencia CPU (ms/frame) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Modelo A (Elegido) | `--%` | `--` | `-- M` | `-- ms` | `--` |
| Modelo B (Alternativa) | `--%` | `--` | `-- M` | `-- ms` | `--` |

## 6. Cómo instalar y reproducir
Ejecuta los siguientes 5 comandos para clonar el proyecto, instalar dependencias, descargar los datos, entrenar y evaluar:

```bash
git clone [https://github.com/YGarrett/wwii-aircraft classifier.git](https://github.com/YGarrett/wwii-aircraft-classifier.git) && cd wwii-aircraft-classifier
pip install -r requirements.txt
python data/download_data.py
python src/train.py
python src/evaluate.py
```

## 7. Demo en tiempo real:
Con los pesos entrenados descargados en la carpeta models/ (o ejecutando el script directamente con cámara web/video):
```bash
python app/demo.py --source 0
```

## 8. Video de respaldo:


## 9. Limitaciones
Tamaño del conjunto de prueba: El split original cuenta con solo 5 imágenes por clase en validación y prueba, lo que puede introducir varianza en las métricas por clase.

Condiciones visuales: El rendimiento puede degradarse ante oclusiones severas, fotos en blanco y negro muy deterioradas o ángulos extremos (ej. vista completamente ventral) subrepresentados en el entrenamiento.

Dominio cerrado: El modelo siempre asignará una de las 30 clases conocidas; ante un avión moderno o un objeto distinto, requiere un umbral de confianza para abstenerse.

