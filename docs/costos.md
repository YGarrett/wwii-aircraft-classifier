# Análisis de Costos Computacionales y Operativos

## 1. Costo de entrenamiento
* **Hardware:** GPU NVIDIA T4 (Kaggle Notebooks).
* **Tiempo de entrenamiento (5 épocas):** `7.68 min` (EfficientNet-B0) y `2.51 min` (ResNet50).
* **Costo económico:** `$0.00 USD` (entorno gratuito; equivalente a `~$0.05 USD` en instancias cloud bajo demanda).

## 2. Comparativa de inferencia en CPU
| Modelo | Parámetros | Tamaño en disco | Latencia CPU | FPS |
| :--- | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | **4.05 M** | **~16 MB** | **43.6 ms** | **22.9** |
| ResNet50 | 23.57 M | ~92 MB | 89.4 ms | 11.2 |

## 3. Justificación operativa
EfficientNet-B0 ocupa **5.8× menos almacenamiento/RAM** y duplica la tasa de cuadros en CPU estándar, permitiendo operar en laptops convencionales de museos o archivos sin costo de servidores GPU.