# 🏥 ¿Neumonía o Armonía? - Clasificación Asistida de Radiografías de Tórax

Este proyecto desarrolla un pipeline completo de procesamiento de imágenes y clasificación automática mediante Inteligencia Artificial para la detección asistida de **Neumonía** a partir de radiografías digitales de tórax. El trabajo ha sido estructurado y simulado bajo el rol de consultoría de ciencia de datos.

> **👀 Ver el notebook ejecutado (con gráficos y salidas):**  
> [**Abrir proyecto en GitHub Gist**](https://gist.github.com/katiord/ccb0e56fdcf6dca4df27618cf7f08281#file--neumon-a-o-armon-a-datos-no-estructurados-ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/gist/katiord/ccb0e56fdcf6dca4df27618cf7f08281/-neumon-a-o-armon-a-datos-no-estructurados.ipynb)

## 👥 Integrantes del Grupo ("Los Pépticos")
- **Mauro Costilla**
- **Tomás Di Pietro**
- **Katia Ordoñez**
- **Sabrina López Arijón**

**Materia:** Técnicas de Gestión y Análisis de Datos No Estructurados  
**Profesores:** Juana López y Luis Britti  

---

## 📌 1. Planteamiento del Problema
La neumonía es una enfermedad pulmonar infecciosa aguda que representa una de las principales causas de hospitalización y mortalidad a nivel mundial, principalmente en poblaciones de riesgo como infantes, ancianos y pacientes inmunocomprometidos.

**Objetivo de Pepticorp S.A.:** Crear un sistema automatizado complementario para el diagnóstico médico que optimice el flujo de trabajo en centros de salud y minimice críticamente el descarte erróneo de pacientes enfermos (Falsos Negativos).

---

## 📊 2. El Dataset
Se utilizó el repositorio público de Kaggle: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data) que consta de radiografías divididas originalmente en dos clases principales:
- **NORMAL:** Pacientes sanos.
- **PNEUMONIA:** Pacientes cursando un cuadro infeccioso bacteriano o viral.

---

## 🛠️ 3. Pipeline de Preprocesamiento y Calidad de Datos
Para garantizar la estabilidad del entrenamiento de Machine Learning, el flujo de datos implementó los siguientes pasos de curación:

1. **Detección de Duplicados (Hash MD5):** Se escanearon digitalmente los bytes de las imágenes para calcular el hash criptográfico MD5. Esto permitió identificar y remover de forma segura **32 imágenes duplicadas exactas** distribuidas en el set de datos para evitar sesgos y fuga de información.
2. **Redimensionamiento Uniforme con Padding:** Debido a la amplia discrepancia de dimensiones originales en las imágenes (desde ~500px hasta >2000px), se adaptaron todas a una resolución unificada de **300x300 píxeles**. Se aplicó una escala constante manteniendo la relación de aspecto original y rellenando los bordes excedentes (*padding*) con color negro absoluto para evitar deformaciones clínicas de la imagen anatómica.
3. **Normalización:** Se ajustó la escala de píxeles al rango [0.0, 1.0].

---

## 🤖 4. Extracción de Características (Vectorización)
Para este dataset de imágenes no estructuradas, se aplicó la técnica de **Transfer Learning**:
- **Modelo Base:** `MobileNetV2` (preentrenada en el dataset ImageNet).
- **Procedimiento:** Se removió la capa de clasificación superior (`include_top=False`) con un pooling global promedio (`pooling='avg'`), reduciendo cada radiografía de tórax preprocesada a un vector denso de **1,280 características numéricas** de alta discriminación visual.

---

## 🧪 5. Selección y Entrenamiento de Modelos
Se consolidó el conjunto total y se realizó una partición estratificada del **90% para Entrenamiento** y un **10% para Prueba** (imágenes completamente aisladas para testeo final).

Se utilizó `GridSearchCV` configurando un pipeline robusto que incluía `StandardScaler` y una Validación Cruzada Estratificada de 3 pliegues (`StratifiedKFold`):

### Modelos Evaluados:
- **Regresión Logística** (Sintonización del parámetro de regularización `C`)
- **Random Forest** (Seleccionado - Búsqueda en profundidad máxima y tamaño mínimo de hojas)
- **KNN con reducción de dimensionalidad PCA** (Búsqueda sobre el número de vecinos `k` y peso por distancia)

### 🎯 Métrica Crítica: Optimización sobre F2-Score
En aplicaciones médicas de screening, el costo clínico de omitir un diagnóstico positivo de neumonía (un Falso Negativo) es mucho mayor al costo de una falsa alarma (Falso Positivo). Por esta razón, el modelo óptimo no se seleccionó mediante Exactitud (Accuracy), sino maximizando el **F2-Score**, el cual penaliza con el doble de peso a los Falsos Negativos en favor de la Sensibilidad o **Recall**.

---

## 🏆 6. Evaluación de Resultados en Prueba (Datos No Vistos)
Tras el proceso de `GridSearchCV`, el modelo final elegido fue **Random Forest**. Al evaluarse de manera definitiva sobre el conjunto de test aislado (**583 pacientes**), demostró una excelente solidez y capacidad de generalización:

| Métrica | Desempeño en Prueba |
| :--- | :---: |
| **Accuracy** | **94.2%** |
| **Precision** | **94.3%** |
| **Recall (Sensibilidad)** | **97.9%** |
| **F1-Score** | **96.1%** |
| **F2-Score** | **96.8%** |
| **ROC-AUC** | **98.0%** |

### 📉 Matriz de Confusión Concreta:
- 🟢 **Verdaderos Positivos (Neumonías correctamente detectadas):** 416 casos.
- 🟢 **Verdaderos Negativos (Sanos correctamente identificados):** 133 casos.
- 🔴 **Falsos Negativos (Neumonías omitidas):** Únicamente **9 de 425 casos reales (2.1% de error)**.
- 🟠 **Falsos Positivos (Falsas Alarmas):** **25 de 158 personas sanas (15.8%)**.

> **Conclusión:** El modelo de **Random Forest** cumple satisfactoriamente con el propósito de optimización médica, logrando que el **97.9%** de los pacientes con sospecha o presencia de neumonía sean retenidos a tiempo para su intervención clínica.

---

## 🛠️ Tecnologías y Librerías Utilizadas

- **`opencv-python`:** Carga las radiografías y las redimensiona a 300x300 px aplicando bordes negros (*padding*).
- **`tensorflow`:** Carga la red neuronal **MobileNetV2** para extraer las características visuales clave de cada imagen.
- **`scikit-learn`:** Divide los datos, realiza la validación cruzada y entrena el clasificador final (**Random Forest**).
- **`pandas`:** Organiza los resultados y métricas del modelo en tablas claras.
- **`numpy`:** Procesa las imágenes y los resultados como matrices numéricas rápidas.
- **`matplotlib`:** Muestra las imágenes de ejemplo en pantalla.
- **`plotly`:** Genera los gráficos interactivos (comparativas, matrices de confusión y curvas ROC).
- **`joblib`:** Guarda y carga los modelos ya entrenados para no perder tiempo reentrenando.
- **`kagglehub`:** Descarga automáticamente el dataset original directamente de Kaggle.

---

## 🚀 7. Cómo Ver y Ejecutar el Proyecto

### Opción A: Solo visualizar los resultados (sin ejecutar código)
Si querés recorrer el notebook completo con sus celdas, tablas y gráficos ya generados, ingresá directamente al [GitHub Gist del proyecto](https://gist.github.com/katiord/ccb0e56fdcf6dca4df27618cf7f08281#file--neumon-a-o-armon-a-datos-no-estructurados-ipynb).

### Opción B: Ejecutar el proyecto en Google Colab (recomendada)
1. Abrí el notebook haciendo clic en el botón **Open in Colab** al inicio de este README (o desde [colab.research.google.com](https://colab.research.google.com/) > pestaña **GitHub** > pegando la URL del Gist o del repositorio).
2. *(Opcional, para acelerar la extracción de características con MobileNetV2)* En el menú superior, ve a **Entorno de ejecución > Cambiar tipo de entorno de ejecución** y seleccioná **GPU (T4)**.
3. Hacé clic en **Entorno de ejecución > Ejecutar todas** (o ejecutá las celdas en orden con `Shift + Enter`).
4. Al ejecutar la celda de descarga de datos, `kagglehub` descargará automáticamente el dataset **Chest X-Ray Images (Pneumonia)** desde Kaggle sin necesidad de subir archivos manualmente.
5. Para guardar una copia propia y editar el código, ve a **Archivo > Guardar una copia en Drive**.

> **Nota sobre tiempos de ejecución:** El preprocesamiento de las radiografías, la vectorización con `MobileNetV2` y la búsqueda de hiperparámetros con `GridSearchCV` pueden tardar varios minutos dependiendo del hardware asignado por Colab. Una vez finalizada la ejecución, el modelo entrenado se puede reutilizar con `joblib`.
