# Evaluación de Robustez y Arquitectura de Despliegue

## 1. Pruebas de robustez ante degradaciones visuales
Se evaluó EfficientNet-B0 sobre `test` (150 imágenes) bajo degradaciones comunes en archivos históricos y video en vivo:

| Condición | Accuracy | Variación vs. Original |
| :--- | :---: | :---: |
| Original (Sin perturbación) | **94.00 %** | Base |
| Baja iluminación (-40 % brillo) | **92.00 %** | `-2.00 %` |
| Escala de grises (sintético) | **88.00 %** | `-6.00 %` |
| Desenfoque gaussiano (kernel 5×5) | **87.33 %** | `-6.67 %` |

![Resultados de robustez](figuras/robustez_resultados.png)

## 2. Auditoría de subgrupos
* **Color (`n=100`):** `93.00 %` de exactitud.
* **Blanco y negro / baja saturación real (`n=50`):** `96.00 %` de exactitud. El modelo no presenta sesgo contra material histórico monocromático porque el entrenamiento incluye fotografías originales en B&N.
* **Clases con menor F1:** `Boeing B-29 Superfortress` (`0.667`), `Republic P-43 Lancer` (`0.750`), `Boeing B-17 Flying Fortress` (`0.833`) y `Seversky P-35` (`0.833`), explicadas por parentesco de diseño y similitud geométrica.

## 3. Despliegue en tiempo real (`app/demo.py`)
Pipeline en OpenCV + PyTorch (`torch.no_grad()`): lectura de frame -> redimensionamiento `224×224` -> normalización -> inferencia -> filtro de confianza (`>= 0.50`) -> superposición de etiqueta y FPS en pantalla.