# Datasheet: Iconic WWII Aircraft Images-Classification

## 1. Motivación y propósito
* **Dataset:** Iconic WWII Aircraft Images-Classification (Kaggle).
* **Uso en este proyecto:** Entrenamiento y evaluación de un clasificador de 30 modelos icónicos de aeronaves de la Segunda Guerra Mundial para asistencia en museos de aviación, archivos históricos y documentación audiovisual.

## 2. Composición
* **Total de instancias:** 7,617 imágenes válidas (0 archivos corruptos detectados).
* **Clases:** 30 modelos de aeronaves de la WWII.
* **Formato y resolución:** 100 % de las imágenes están estandarizadas en `224×224` píxeles, espacio de color RGB, formato `.jpg`.
* **Particiones (Splits) originales:**
  * `train`: 7,317 imágenes (~96.1 %)
  * `valid`: 150 imágenes (5 imágenes por clase, ~2.0 %)
  * `test`: 150 imágenes (5 imágenes por clase, ~2.0 %)

### Distribución de clases (Train)
* **Clase mayoritaria:** North American P51 Mustang (353 imágenes).
* **Clase minoritaria:** `[Nombre de la clase mínima]` (~170 imágenes).
* **Ratio de desbalanceo (max/min):** `2.08x` (desbalanceo moderado).

![Distribución de clases](figuras/distribucion_clases.png)
![Muestras del dataset](figuras/muestras_dataset.png)

## 3. Recolección, preprocesamiento y privacidad
* **Origen:** Recopilado de fuentes públicas en internet y publicado en Kaggle (`gpiosenka/iconic-wwii-aircraft-imagesclassification`).
* **Preprocesamiento original:** Recorte y redimensionamiento a `224×224×3`.
* **Datos personales y privacidad:** El conjunto de datos contiene exclusivamente fotografías e ilustraciones de aeronaves militares históricas. No incluye rostros identificables ni datos personales sensibles.

## 4. Limitaciones y sesgos conocidos
* **Tamaño reducido de validación y prueba:** Contar con solo 5 imágenes por clase en `valid` y `test` implica que cada error altera en 20 puntos porcentuales el *recall* de esa clase específica.
* **Variabilidad visual:** Mezcla de fotografías a color modernas (aviones restaurados en exhibiciones aéreas), fotos históricas en blanco y negro, y ángulos predominantes de tres cuartos o en vuelo.
* **Dominio cerrado:** No incluye una clase "fondo" o "no es avión", por lo que en producción se requerirá un umbral de confianza mínima.