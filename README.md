# Detección de desastres reales en tweets

Caso Kaggle — Aprendizaje Computacional (APC), 2026.

**Autores (Nombre · NIU):**
- David Sola Moreno · 1708226
- Yingying Ye · 1711569

## Pregunta y datos
¿Qué modelo clásico y qué representación de texto permiten distinguir tweets que hacen referencia a desastres reales de otros mensajes? ¿Aportan valor los metadatos?

Fuente: [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started). 7.613 registros etiquetados (`train.csv`), 3.263 registros sin etiqueta (`test.csv`), plantilla `sample_submission.csv`. Clasificación binaria (`1` desastre, `0` no desastre). Los datos incluidos son los CSV facilitados para este caso; para publicar el repositorio, verifica las condiciones de uso de Kaggle o elimina los CSV y descarga los originales desde la competición.

## Método
- Partición reproducible de 6.090 tweets de entrenamiento y 1.523 de test interno mediante `StratifiedGroupKFold`, semilla 42, agrupando texto normalizado. Ningún grupo de texto normalizado aparece en ambos conjuntos.
- EDA solo en train. Análisis de ausencias, distribución, correlaciones, longitud, presencia de metadatos y vocabulario.
- Baseline Dummy y cuatro clasificadores: Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest. GridSearchCV de cinco folds agrupados y estratificados. TF-IDF y transformaciones aprendidas dentro de Pipeline.
- Ablación con Bag of Words, n-gramas de caracteres, atributos numéricos y metadatos. Selección por F1 positivo en CV; test interno utilizado solo tras congelar la configuración.
- Comparación pareada por folds del ganador frente a cada candidato (prueba t corregida de Nadeau y Bengio) e intervalos bootstrap al 95% en el test interno, remuestreando grupos de texto normalizado.

## Reproducción
Probado con Python 3.13.5. Desde la raíz del repositorio:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell (en lugar del comando anterior): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter lab
```

Abre `notebooks/01_proyecto.ipynb` y ejecuta todas las celdas en orden (Restart Kernel and Run All). Alternativamente:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_proyecto.ipynb --output 01_proyecto.ipynb --ExecutePreprocessor.timeout=900
```

El notebook crea `figures/` y `results/`. Para regenerar el informe HTML: `jupyter nbconvert --to html notebooks/01_proyecto.ipynb --output-dir . --output informe --HTMLExporter.language_code=es`. Con las versiones fijadas los resultados son deterministas; entre sistemas operativos pueden variar en la cuarta cifra decimal (desempates de `max_features` en los n-gramas de caracteres). Las cifras de este README proceden de una ejecución en Windows 11. `data/train.csv`, `data/test.csv` y `data/sample_submission.csv` deben estar presentes. Si se descargan desde Kaggle, no modificar los nombres. Los tiempos dependen del equipo.

## Estructura
- `notebooks/01_proyecto.ipynb`: análisis completo, código y conclusiones.
- `informe.html`: exportación del notebook ejecutado.
- `data/`: CSV originales.
- `figures/`: gráficas exportadas.
- `results/`: comparativas CV, búsquedas, pruebas pareadas (`paired_tests.csv`), partición, predicciones, métricas con IC (`test_metrics_ci.csv`), análisis de errores y submission.
- `requirements.txt`: dependencias fijadas.

## Resultados

| Modelo (TF-IDF de palabras) | F1 CV | Desviación folds |
|---|---:|---:|
| Dummy | 0.0000 | 0.0000 |
| Multinomial Naive Bayes | 0.7282 | 0.0162 |
| Logistic Regression | 0.7427 | 0.0123 |
| Linear SVM | 0.7421 | 0.0097 |
| Random Forest | 0.6862 | 0.0142 |

**Modelo final:** Logistic Regression con TF-IDF de palabras (1–2) y caracteres (`char_wb`, 3–5), `C=0.5`, `class_weight='balanced'`. F1 CV = **0.7572** (desviación 0.0089). Se eligió antes de evaluar el test.

![Comparación de modelos](figures/06_models.png)

![Ablación](figures/07_ablation.png)

Los caracteres mejoran en 0.0145 el F1 respecto al TF-IDF de palabras y el ganador supera a ese modelo en los cinco folds, pero la prueba pareada corregida no permite afirmar que la diferencia sea real (p ≈ 0.13); solo es clara frente a Bag of Words, Random Forest y los atributos numéricos solos (p < 0.01). Los metadatos de keyword mejoran ligeramente la configuración con atributos numéricos, mientras añadir location reduce el F1. Random Forest tiene precision alta y recall bajo; la métrica F1 penaliza ese desequilibrio. Dummy obtiene accuracy 0.5703 pero no identifica ningún positivo.

| Métrica en test interno | Valor | IC95% bootstrap |
|---|---:|---:|
| F1 | 0.7733 | 0.739–0.803 |
| Accuracy | 0.8063 | 0.784–0.826 |
| Precision | 0.7774 | 0.738–0.814 |
| Recall | 0.7691 | 0.729–0.805 |
| ROC-AUC | 0.8776 | 0.856–0.896 |

El F1 de CV (0.7572) cae dentro del intervalo del test: ambas estimaciones son coherentes.

![Matriz de confusión](figures/08_confusion.png)

725 verdaderos negativos, 503 verdaderos positivos, 144 falsos positivos y 151 falsos negativos. El grupo de más de 20 palabras muestra la mayor tasa de error entre los grupos analizados (21.71%, n=258); se trata de una observación descriptiva, sin prueba estadística.

## Discusión y limitaciones
El contenido textual es esencial: los atributos numéricos solos obtienen F1 0.6141. Los n-gramas de caracteres pueden representar variantes ortográficas y fragmentos de palabras. Entre los coeficientes positivos aparecen *in* y *at*: marcan un registro de noticia que localiza el suceso («in Saudi», «at least»), mientras que *you* y *my* se asocian a mensajes personales. Es señal útil, pero también indica que el modelo aprende en parte el estilo de redacción. La ubicación libre tiene ausencias y formatos heterogéneos. Algunas etiquetas son ambiguas; incluso después de agrupar duplicados normalizados, puede haber mensajes sobre un mismo evento en conjuntos diferentes. El test no mide la generalización temporal ni el rendimiento de un sistema de verificación de emergencias real. Un posible uso es priorizar tweets para revisión humana. Se podrían probar representaciones contextuales y validación por evento o tiempo si se dispone de esa información.

La predicción `results/submission.csv` se obtiene reajustando el modelo congelado sobre todo el conjunto etiquetado. No se ha enviado a Kaggle y no se conoce su puntuación en el leaderboard.

## Declaración de uso de IA
Se ha utilizado Claude (Anthropic) para revisar el proyecto, reorganizar el código para mejorar su legibilidad, corregir errores y verificar que aspectos como comparación pareada por folds, los intervalos bootstrap y el análisis de palabras funcionales sean correctos i no sufran de data leakage. Todos los resultados se han regenerado ejecutando el nbotebook.
