# Model Card: WWII Aircraft Classifier (EfficientNet-B0)

## Detalles del modelo
* **Arquitectura:** EfficientNet-B0 ajustado (*fine-tuning* completo) con cabeza lineal de 30 salidas (`4.05 M` parámetros).
* **Tarea:** Clasificación multiclase de 30 aeronaves icónicas de la Segunda Guerra Mundial.
* **Entrada / Salida:** Imagen RGB `224×224×3` normalizada -> Probabilidades Softmax sobre 30 clases.

## Uso previsto y usuarios
* **Usuarios:** Curadores de museos aeronáuticos, archivistas históricos y educadores.
* **Fuera de alcance:** Navegación aérea real, defensa o identificación de aeronaves modernas fuera de las 30 clases entrenadas.

## Métricas y evaluación
* **Dataset:** *Iconic WWII Aircraft Images-Classification* (7,317 train, 150 valid, 150 test).
* **Rendimiento en Test:** Accuracy: `94.00 %` | F1-Macro: `0.939` | Latencia CPU: `43.6 ms` (`22.9 FPS`).
* **Auditoría de subgrupos:** Fotos a color (`n=100`): `93.00 %` | Fotos B&N o baja saturación (`n=50`): `96.00 %`.

## Limitaciones y sesgos
* Split de prueba reducido (5 imágenes por clase).
* Confusiones concentradas entre aeronaves de linaje directo con silueta similar: `Boeing B-29` vs. `Boeing B-17` y `Republic P-43 Lancer` vs. `Seversky P-35`.
* Requiere umbral de confianza (`threshold = 0.50`) para abstenerse ante objetos desconocidos.