# Qué explica cada modelo: llamadas al 911, Montgomery County, PA

Complemento del notebook [Modelado_911_Calls_Montgomery.ipynb](Modelado_911_Calls_Montgomery.ipynb). Todos los números salen de las celdas del notebook (secciones 5 a 8.1).

**Objetivo**: pronosticar `n_calls`, la cantidad de llamadas por hora.
**Test**: los últimos 30 días (720 horas), del 29/06/2020 16:00 al 29/07/2020 15:00.
**Métrica principal**: RMSE en llamadas por hora.

---

## 1. Antes de comparar: tres cosas que hay que tener en cuenta

### 1.1 No todos los modelos usan la misma información

| Esquema | Modelos | Qué ven al pronosticar |
|---|---|---|
| **A ciegas, desde un origen fijo** | SARIMA, SARIMAX, Prophet, LSTM con origen fijo | Solo el train. Pronostican las 720 horas de una vez, desde el 29/06, sin ver ningún dato del test. |
| **Actualizado con datos reales** | Naive lag 24, Naive lag 168, LSTM rolling 24 h | Para cada hora del test usan los valores **reales** de 24 h (o 168 h) antes, así que se van actualizando con datos del propio test. |

Los modelos solo son comparables **dentro del mismo esquema**. Que el SARIMA le gane al naive de lag 24 tiene más mérito del que parece, porque lo hace con menos información.

### 1.2 Dos días anómalos dominan el error

El **lunes 06/07** y el **viernes 10/07** tuvieron ~547 llamadas, unas 1.6 veces un día típico del test, concentradas a la tarde (a las 15 h del 06/07 hubo 96 llamadas). Son 2 de los 30 días, pero:

- Explican una parte grande del error de **todos** los modelos. Por eso se reporta también el RMSE sin esos dos días.
- Explican por qué la franja de 12 a 17 h es la peor para todos.
- **Inflan el promedio de lunes y viernes.** Con anomalías, esos días promedian ~393 llamadas; sin ellas, 341 y 344, como cualquier otro día hábil.

### 1.3 En el test casi no hay patrón semanal

Sin los días anómalos, el volumen de julio de 2020 de lunes a sábado queda entre 0.98 y 1.04 del promedio, y solo el domingo baja (0.94). En un año normal es muy distinto: en 2019 el domingo estaba en 0.83 y el viernes en 1.08. Además, el test cae justo después del confinamiento por COVID: el promedio diario de 2020 es ~343 llamadas, contra ~408 en 2019.

Las tres cosas condicionan qué modelos pueden lucirse en este test.

---

## 2. Resumen

| Modelo | Esquema | RMSE | RMSE sin 06/07 y 10/07 | Sesgo (pred − real) | En una frase |
|---|---|---|---|---|---|
| **SARIMA(2,0,1)(1,1,1,24)** | A ciegas | **6.47** | **5.06** | −1.12 | Perfil diario promedio de los últimos 90 días, sin ruido |
| SARIMAX + día de semana | A ciegas | 6.49 | — | −1.05 | Igual que el SARIMA; no hay semana que aprovechar |
| SARIMAX + día de semana + outlier | A ciegas | 6.57 | — | −1.83 | Mejor ajuste en train, nivel más bajo |
| Prophet (base) | A ciegas | 6.59 | 5.25 | −1.55 | Distingue días y da buenos intervalos, pero con la forma pre-COVID |
| LSTM, origen fijo (ensamble de 5) | A ciegas | 6.62 | 5.26 | −1.61 | Acierta el nivel, pero con la forma pre-COVID (como Prophet) |
| SARIMAX + outlier | A ciegas | 6.64 | — | −1.86 | Mejor AIC; el nivel le queda bajo |
| **LSTM rolling 24 h** | Actualizado | **6.41** | **5.18** | +0.04 | Nivel y forma recientes, sin copiar el ruido |
| Naive lag 24 | Actualizado | 8.38 | 7.65 | −0.06 | Copia ayer, con su ruido y sus anomalías |
| Naive lag 168 | Actualizado | 8.71 | 7.75 | −0.26 | Copia la semana pasada, con su ruido y sus anomalías |

Leyenda de las fichas: ✅ explica bien · 🟡 explica a medias · ❌ no ve.

---

## 3. Modelo por modelo

### 3.1 Naive estacional lag 24: "hoy = ayer"

**Cómo pronostica**: para cada hora copia el valor real de la misma hora del día anterior.

- ✅ **Forma del día**: su perfil horario medio es prácticamente idéntico al real, porque es el real de un día antes.
- ✅ **Nivel reciente**: como copia ayer, sigue cualquier cambio de nivel con un día de retraso. Su sesgo es ~0 (−0.06).
- 🟡 **Cambio de día de la semana**: el lunes copia el domingo y predice 322 llamadas contra 341 reales. En este test el error es moderado porque el domingo es apenas más bajo. En un período normal (2019: domingo 0.83, lunes 1.04 del promedio) sería bastante mayor.
- ❌ **Que una anomalía no se repite**: copia cada día anómalo al día siguiente. El martes 07/07 y el sábado 11/07 predice ~547 llamadas. El pico de 96 llamadas del 06/07 a las 15 h lo predice para el 07/07 a las 15 h, cuando hubo 22. **Paga dos veces cada evento**, y por eso sus peores días son el martes y el sábado (RMSE 10.8 y 8.7).
- ❌ **El ruido**: copiar un valor puntual arrastra el ruido de ese valor. El error termina siendo "ruido de hoy − ruido de ayer", con aproximadamente el doble de varianza que el de un modelo que predijera el promedio.

### 3.2 Naive estacional lag 168: "hoy = mismo día de la semana pasada"

**Cómo pronostica**: para cada hora copia el valor real de la misma hora 7 días antes.

- 🟡 **Patrón semanal**: es el único baseline que lo incorpora, pero en este test casi no existe (punto 1.3), así que no le aporta ventaja: sin anomalías queda apenas peor que el naive 24 (7.75 contra 7.65).
- 🟡 **Forma del día**: correcta, pero es el más ruidoso de todos (correlación con lo real 0.53, la menor).
- ❌ **Cambios de nivel**: su información siempre tiene 7 días de antigüedad.
- ❌ **Repite las anomalías una semana después**: el lunes 13/07 y el viernes 17/07 predice ~547 llamadas. En lunes y viernes normales predice en promedio 414 y 418, contra 341 y 344 reales, y el lunes es su peor día (RMSE 12.2 sin anomalías). En el promedio con anomalías parece "acertar" lunes y viernes (394 contra 392), pero es **casualidad**: predice el pico en la semana equivocada.

### 3.3 SARIMA(2,0,1)(1,1,1,24): el mejor a ciegas

**Cómo pronostica**: se entrena con los últimos 90 días del train (31/03 al 29/06/2020). En validación, las ventanas de 30, 90, 120 y 180 días empataron. El coeficiente estacional estimado es `ma.S.L24 = −0.976`, casi −1. Con la diferencia estacional, eso hace que el modelo se comporte como un **perfil diario promedio de los días de entrenamiento**, que se repite igual todos los días del test: 331 llamadas por día. La parte AR(2) solo afecta las primeras horas.

- ✅ **Ciclo diario sin ruido**: al promediar 90 días, no carga el ruido de ningún día en particular. Tiene la predicción más suave (desvío 6.4, contra 9.1 de la serie real) y aun así una de las correlaciones más altas con lo observado (0.71). Le gana a los dos naive en **todas** las franjas horarias y en **todos** los días de la semana.
- ✅ **No copia anomalías**: el 07/07 a las 15 h predice 21 llamadas (hubo 22). Su error no empeora a lo largo del horizonte. Por semana del test: 8.8, 6.6, 4.5 y 5.5; la primera semana es la peor porque contiene el 06/07 y el 10/07.
- ✅ **Nivel de 2020**: como aprende solo del régimen reciente, su nivel queda entre los más cercanos al del test (sesgo −1.12; solo el SARIMAX con día de semana, que comparte la misma ventana, tiene uno algo menor).
- 🟡 **Forma del día de la ventana COVID**: ubica el pico al mediodía (24 llamadas a las 12–13 h) y **subestima la tarde**, que en julio ya se estaba recuperando: a las 18 h predice 17 y hubo 22, y a las 14–15 h predice 21–22 contra 25–26 reales.
- 🟡 **Nivel**: igual subestima un poco, unas 12 a 27 llamadas por día según se excluyan o no los días anómalos, porque la ventana tenía menos volumen que julio.
- ❌ **Estacionalidad semanal**: con `s=24` no puede representarla. Predice lo mismo para el domingo que para el jueves. En este test le cuesta poco (punto 1.3).
- ❌ **Picos**: en el 5% de las horas con más llamadas (37 de promedio) predice ~20.
- ❌ **Intervalos de confianza**: cubren el 99% de las horas cuando deberían cubrir el 95%. Son demasiado anchos (~42 llamadas), inflados por el outlier del 03/06/2020 (1.400 llamadas), que cae dentro de la ventana, y por residuos de colas muy pesadas (curtosis ≈ 414). El Ljung-Box rechaza ruido blanco (p ≈ 0.02), aunque ninguna autocorrelación residual individual es grande.

### 3.4 SARIMAX: SARIMA + variables exógenas

**Cómo pronostica**: es una regresión con errores SARIMA (`n_calls = β·X + u`, con `u` ~ el mismo SARIMA). Probamos tres variantes, elegidas por AIC en train:

| Variante | AIC | RMSE test |
|---|---|---|
| SARIMA sin exógenas (referencia) | 14.759 | 6.47 |
| + 6 dummies de día de semana | 14.765 | 6.49 |
| + intervención por outlier (03/06 y 04/06) | **14.673** | 6.64 |
| + día de semana + outlier | 14.680 | 6.57 |

- ✅ **Intervención por outlier**: es el mejor modelo **estadísticamente**. Mejora el AIC en 86 puntos y angosta los intervalos (de 42 a 38 llamadas de ancho), porque el outlier pasa a tener un coeficiente propio y deja de inflar la varianza.
- 🟡 **Domingo más bajo**: es el único efecto de día de semana que se mantiene estable en todas las variantes (≈ −1.9 llamadas por hora contra el lunes). Lo demás es ruido o está contaminado (ver abajo).
- ❌ **Patrón semanal real**: las dummies no tienen qué capturar en este test (punto 1.3). Además, en la ventana de train el patrón está **contaminado por el outlier**: el 03/06 y el 04/06 fueron miércoles y jueves, así que el modelo con solo dummies estima un "efecto miércoles/jueves" de +1.45 llamadas por hora. Al agregar la intervención, ese efecto desaparece (−0.32 y −0.73).
- ❌ **El nivel, en la variante con intervención**: al aislar el outlier, el nivel estimado baja (sesgo −1.86 contra −1.12). Sin la intervención, el outlier "levantaba" el nivel y compensaba **por casualidad** la recuperación de julio. Por eso el mejor modelo por AIC es peor en el test: queda más expuesto al problema de fondo (la ventana COVID tiene menos volumen que el test).

**Lectura**: el SARIMAX es la herramienta correcta para incorporar calendario e intervenciones, pero en este test el error no viene de la estacionalidad semanal, sino de los días anómalos y del nivel.

### 3.5 Prophet (configuración base)

**Cómo pronostica**: es una regresión aditiva `tendencia + estacionalidad diaria + semanal + anual`, con estacionalidades de Fourier, estimada con Stan. No es una red neuronal. Se entrena con **toda la historia** (~4.5 años). La variante se eligió por validación entre 6 configuraciones, y ganó la base. No tiene componente autorregresivo: pronostica solo con el calendario.

- ✅ **Intervalos bien calibrados**: es su gran ventaja. Cubren el 93% de las horas (nominal 95%) con un ancho de ~20 llamadas, la mitad que el SARIMA. Para dimensionar operadores con margen de seguridad, son los más útiles.
- ✅ **Distingue días hábiles**: de miércoles a viernes predice 337–348 llamadas, contra 344–353 reales.
- 🟡 **Patrón semanal, pero el histórico**: aprendió la semana de 4.5 años (domingo ≈ 0.83 del promedio), más marcada que la de julio de 2020 (0.94). **Subestima mucho los fines de semana**: el domingo predice 262 contra 323, y el sábado 307 contra 338.
- 🟡 **Forma del día, también la histórica (pre-COVID)**: sobreestima la mañana (7–8 h: 12–16 llamadas contra 11–14) y aplana el pico de la tarde (14–15 h: 21–22 contra 25–26).
- ❌ **La madrugada**: predice 2–3 llamadas entre las 2 y las 4 h, contra ~5.5 reales. En modo aditivo, la amplitud del ciclo diario, estimada con el volumen pre-COVID (más alto), se suma a una tendencia que ahora es más baja, y el valle queda demasiado hundido. El modo multiplicativo debería corregirlo, pero en validación no compensó en el total.
- ❌ **Nivel reciente**: sin componente autorregresivo, no se entera del nivel de las últimas semanas. Solo extrapola la tendencia (sesgo −1.55).
- ❌ **Días anómalos**: no los anticipa, aunque tampoco los copia.

**Lectura**: llega a un error parecido al del SARIMA por el camino opuesto. El SARIMA acierta el nivel y la forma de 2020, pero no distingue días. Prophet distingue días y da buenos intervalos, pero con la forma de un período "normal" que ya no aplica.

### 3.6 LSTM con origen fijo (ensamble de 5 semillas)

**Cómo pronostica**: es una red recurrente (1 capa LSTM de 64 unidades + 1 capa lineal) que lee las últimas 168 horas, más la hora y el día codificados con seno y coseno, y predice las próximas 24. Para el test pronostica 24 h, usa esas predicciones como entrada y repite 30 veces. Se entrena con toda la historia. En validación se eligió la **normalización por ventana**, que resta el nivel de la semana de entrada (RMSE 5.01, contra 5.39 de la global), y 3 épocas. El modelo final promedia 5 redes con semillas distintas.

- ✅ **Nivel reciente**: por la normalización por ventana, la red predice desvíos respecto del nivel de la última semana, así que el cambio de nivel por COVID no la descoloca.
- ✅ **Distingue días hábiles**: de miércoles a viernes predice 342–345 llamadas, contra 344–353.
- 🟡 **Forma del día y de la semana, la histórica**: su pronóstico es **casi idéntico al de Prophet**. Subestima el domingo (255 contra 323) y el sábado (289 contra 338), hunde la madrugada (2–3 llamadas contra ~5.5) y sobreestima la mañana. La normalización corrige el *nivel*, pero no la *amplitud* de los ciclos, que aprendió de 4.5 años casi todos pre-COVID.
- ❌ **Estabilidad**: es sensible a la semilla. Entre semillas, el RMSE va de 6.53 a 6.92, porque al realimentar sus propias predicciones amplifica diferencias chicas entre entrenamientos. El ensamble (6.62) no mejora a la semilla típica, pero elimina el riesgo de quedarse con una mala.
- ❌ **Picos y días anómalos**: igual que todos.
- ❌ **Intervalos y costo**: no da intervalos de confianza (habría que entrenarla con pérdida por cuantiles o usar *dropout* al predecir), no tiene componentes interpretables y tarda ~8 minutos en CPU, contra segundos del SARIMA.

### 3.7 LSTM rolling 24 h (mismo modelo, actualizado con datos reales)

**Cómo pronostica**: es el mismo ensamble de la ficha anterior, pero cada bloque de 24 h usa como entrada la semana **real** previa, igual que los naive. **No es comparable con los modelos a ciegas.**

- ✅ **Mejor resultado de su esquema**: RMSE 6.41, un 23% mejor que el naive de lag 24 con la misma información, y la menor variabilidad entre semillas (6.36–6.49).
- ✅ **Nivel**: sesgo prácticamente nulo (+0.04).
- ✅ **Mucho menos ruido que los naive**: usa la semana completa como contexto, no un valor puntual de 24 o 168 h antes.
- 🟡 **Forma reciente, a medias**: al ver la semana real anterior, corrige en parte el sesgo histórico. La madrugada sube a 4–5 llamadas y el domingo a 297, pero no llega a los valores reales.
- ❌ **Sobreestima los días hábiles**: 364–375 llamadas, contra 341–358 reales.
- ❌ **Picos**: igual que todos.

---

## 4. Lo que no ve ningún modelo

- **Los días anómalos (06/07 y 10/07)**. Ningún modelo basado en la historia y el calendario puede anticipar un evento así. Los naive, además, lo copian después.
- **Las horas pico extremas**. En el 5% de las horas con más llamadas (37 de promedio), todos predicen alrededor de 20–22.

---

## 5. Conclusiones

1. **A ciegas, gana el SARIMA (6.47)**, pero SARIMAX, Prophet y LSTM quedan muy cerca (6.49–6.64). La ventaja del SARIMA viene de aprender solo del régimen reciente (la ventana de 90 días post-COVID), no de una estructura más rica.
2. **Prophet y la LSTM fallan por lo mismo**: aprenden de toda la historia y arrastran la forma pre-COVID de los ciclos diario y semanal. Es una lección sobre los **quiebres de régimen**: más historia no siempre ayuda.
3. **Las mejoras "estructurales" no rinden en este test** (día de semana en el SARIMAX, patrón semanal de Prophet), porque julio de 2020 casi no tiene patrón semanal. En un período normal es esperable que sí aporten.
4. **Si importan los intervalos, Prophet es el mejor** (93% de cobertura, ~20 llamadas de ancho). Los del SARIMA son demasiado anchos y la LSTM no los da.
5. **Con datos actualizados día a día, la LSTM es la mejor (6.41)**. Para saber si le gana al SARIMA en ese esquema, habría que pronosticar el SARIMA también con origen móvil.

**Próximos pasos sugeridos**: (1) evaluar SARIMA y Prophet con origen móvil; (2) repetir la evaluación en un período sin COVID, por ejemplo los últimos 30 días de 2019; (3) probar un ensamble de SARIMA con Prophet o con la LSTM, que cometen errores distintos.
