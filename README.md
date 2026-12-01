# Pronóstico de llamadas al 911 – Montgomery County, PA

Este repositorio contiene el **trabajo práctico de Series Temporales** sobre las llamadas al servicio de emergencias 911 del condado de Montgomery (Pensilvania, EE. UU.). Cubre desde el análisis exploratorio hasta el modelado, la comparación de modelos y la presentación final.

La pregunta que guía el trabajo es: **¿cuántas llamadas llegarán en la próxima hora, y qué tan bien se puede anticipar?** Pronosticar la demanda hora a hora permite dimensionar los turnos de operadores de un centro cuyo presupuesto crece año a año.

## Estructura del proyecto

```
DMST/
│
├── notebooks/
│   ├── EDA_Calls.ipynb                     # primera exploración del dataset
│   ├── EDA_911_Calls_Montgomery.ipynb      # análisis exploratorio completo
│   ├── Modelado_911_Calls_Montgomery.ipynb # experimentos 1 a 4: total de llamadas
│   ├── Modelado_por_categoria_911.ipynb    # experimentos 5 y 6: modelos por tipo de llamada
│   └── Lectura_modelos_911.md              # qué explica, a medias y no ve cada modelo
│
├── scripts/
│   ├── parse_desc.py                       # separa y valida el campo `desc` del dataset
│   ├── predicciones_test.py                # reproduce los modelos y guarda sus predicciones
│   └── figuras_slides.py                   # genera las figuras de la presentación
│
├── docs/
│   ├── TP_911_Montgomery_v4.pptx           # presentación final
│   └── figuras/                            # figuras de la presentación (PNG)
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset

El proyecto utiliza el dataset **Emergency - 911 Calls: Montgomery County, PA**, disponible en Kaggle:

<https://www.kaggle.com/datasets/mchirico/montcoalert>

Cada fila es una llamada con fecha, hora, ubicación, municipio y motivo. Son 663.282 llamadas entre el 10/12/2015 y el 29/07/2020, de tres tipos: **EMS** (emergencias médicas, 50 %), **Traffic** (tránsito, 35 %) y **Fire** (bomberos, 15 %).

La serie que se modela es la **cantidad de llamadas por hora** (40.634 horas). Los notebooks leen el archivo desde `data/911.csv`; si no existe, lo descargan automáticamente con `kagglehub`.

## Notebooks del proyecto

### 1. Primera exploración (`EDA_Calls.ipynb`)

Exploración inicial del dataset: carga, inspección de columnas y primeros gráficos. Es el antecedente del análisis exploratorio completo.

### 2. Análisis exploratorio de datos (`EDA_911_Calls_Montgomery.ipynb`)

Este notebook se enfoca en:

-   Limpieza: duplicados, nulos y huecos de la serie horaria
-   Composición por tipo de llamada, municipio y motivo
-   Ciclos diario, semanal y anual, y su interacción (mapa de calor hora × día)
-   Valores atípicos y el cambio de nivel de 2020 (pandemia)
-   Autocorrelación (ACF y PACF) y tests de estacionariedad (ADF y KPSS)

📌 **Objetivo:** entender la serie y justificar las hipótesis y la elección del SARIMA(2,0,1)(1,1,1)₂₄.

### 3. Modelado del total de llamadas (`Modelado_911_Calls_Montgomery.ipynb`)

Compara modelos para pronosticar el total de llamadas en los últimos 30 días (720 horas):

-   Modelos ingenuos de 24 y 168 horas (línea base)
-   SARIMA(2,0,1)(1,1,1)₂₄, con la ventana de entrenamiento elegida por validación (90 días)
-   SARIMAX con variables de día de semana y de intervención por outliers
-   Prophet
-   LSTM (PyTorch), a ciegas y actualizada cada 24 horas
-   Diagnóstico de residuos, análisis por horizonte, franja horaria y día de la semana

📌 **Objetivo:** responder H1 (¿el SARIMA supera a los ingenuos?) y H2 (¿el patrón semanal deja estructura sin explicar?).

### 4. Modelado por tipo de llamada (`Modelado_por_categoria_911.ipynb`)

Dividido en dos partes:

-   **Parte 1:** el mismo SARIMA para EMS, Traffic y Fire, comparado con el SARIMA del total repartido según la proporción de cada tipo en cada hora (*bottom-up* contra *top-down*), por hora y por turnos de 8 horas, con el test de Diebold-Mariano
-   **Parte 2:** el mejor de 7 candidatos para cada serie (SARIMA, SARIMA logarítmico, SARIMAX, Prophet, binomial negativa, perfil semanal y ensamble SARIMA + Prophet), elegido por validación

📌 **Objetivo:** responder H3 (¿modelar cada tipo por separado da menos error que un modelo del total?).

## Scripts

| Script | Qué hace | Uso (desde la raíz) |
|---|---|---|
| `parse_desc.py` | Separa el campo `desc` en dirección, municipio, fecha y estación, y lo contrasta con las demás columnas | `python scripts/parse_desc.py` |
| `predicciones_test.py` | Reproduce los modelos del notebook de modelado y guarda sus predicciones en `data/predicciones/` (≈ 6 min en CPU) | `python scripts/predicciones_test.py` |
| `figuras_slides.py` | Genera las figuras de la presentación con un estilo uniforme, en `docs/figuras/` | `python scripts/figuras_slides.py` |

`figuras_slides.py` usa las predicciones de `predicciones_test.py` para las figuras de resultados, así que hay que correr ese script primero. Con `--solo eda` genera solo las del análisis exploratorio.

## Resultados principales

| Hipótesis | Resultado |
|---|---|
| **H1:** un SARIMA con ciclo diario supera a los modelos ingenuos | **Se cumple.** RMSE 6,47 llamadas por hora contra 8,38 y 8,71 de los ingenuos (−23 %), pronosticando a ciegas. |
| **H2:** el patrón semanal deja estructura sin explicar | **No se confirma en 2020.** La pandemia borró casi todo el patrón semanal: ni el SARIMAX con día de semana ni Prophet mejoran al SARIMA. |
| **H3:** modelar cada tipo de llamada por separado da menos error | **No se confirma.** Separar por tipo cambia el error menos de 1 %; alcanza con un modelo del total repartido por hora. |

El SARIMA gana porque aprende solo de los últimos 90 días, posteriores al inicio de la pandemia. Prophet y la LSTM aprenden de toda la historia y arrastran la forma previa de los ciclos.

## Reproducibilidad

El proyecto usa Python 3.13 y [`uv`](https://docs.astral.sh/uv/) para el entorno virtual.

```bash
cd project_path
uv venv --python 3.13.18
.venv\Scripts\activate
uv pip install -r requirements.txt
```

PyTorch se instala en su versión para CPU:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Para ejecutar un notebook completo desde la terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/Modelado_911_Calls_Montgomery.ipynb
```

El dataset se descarga solo la primera vez que se ejecuta un notebook. Si `kagglehub` pide autenticación, hay que configurar las credenciales de Kaggle.

## Autores

-   **Jessica Andrea Aquino Torrez**
-   **Pedro José Cataño Castilla**

Este repositorio se desarrolla en el marco de la **Maestría en Explotación de Datos y Descubrimiento del Conocimiento** de la **Universidad de Buenos Aires (UBA)**, como parte de la materia **Series Temporales**.

## Enfoque del repositorio

Este repositorio está orientado a:

-   Comparar modelos estadísticos y de aprendizaje profundo para series de conteo con estacionalidad múltiple
-   Evaluar pronósticos de forma justa: misma prueba, selección por validación y tests de comparación
-   Analizar qué ve y qué no ve cada modelo, además de cuánto se equivoca
-   Servir de referencia para futuros proyectos de pronóstico de demanda horaria
