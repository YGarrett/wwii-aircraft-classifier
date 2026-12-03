# Análisis de Interpretabilidad (Grad-CAM)

## Metodología
Se aplicó **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) sobre la última capa convolucional (`features[-1]`) de EfficientNet-B0 para visualizar las regiones espaciales con mayor peso en la decisión del modelo.

![Ejemplos Grad-CAM](figuras/gradcam_ejemplos.png)

## Hallazgos principales
* **Rasgos discriminativos:** El modelo enfoca su atención en elementos estructurales clave de cada aeronave: geometría del ala (ej. alas de gaviota invertida en el Corsair), forma del empenaje/cola, toma de aire ventral (P-51 Mustang) y configuración de motores.
* **Ausencia de atajos (Shortcut Learning):** Las activaciones se concentran sobre el fuselaje y no sobre el cielo, nubes o pistas de aterrizaje.
* **Análisis de errores:** En las confusiones detectadas en `matriz_confusion.png`, el modelo tiende a confundir cazas monomotor de silueta similar cuando la aeronave aparece muy lejana o con bajo contraste.