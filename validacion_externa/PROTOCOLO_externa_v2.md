# Validacion externa del modelo de riesgo diario: protocolo (10 dic 2026)

Escrito antes de calcular cualquier etiqueta, cualquier prediccion o cualquier
metrica sobre los datos externos. La fecha del commit que introduce este
archivo es la prueba de que las reglas se fijaron primero. Lo que sigue no se
cambia despues de ver resultados; si algo resulta mal pensado, se reporta como
desviacion del protocolo, no se corrige en silencio.

Este protocolo es una **excepcion explicita al congelamiento** del proyecto
(10 oct 2026). Los datos de AstraZeneca siguen congelados: solo se reentrena
el modelo con un conjunto de variables transferible (ver abajo) y se prueba,
sin reajustar, en datos nuevos.

## Que se vio antes de escribir esto (declarado)

- Ramm: la estructura de las tablas y las primeras 4 filas de los experimentos
  EXP001 y EXP010 (tiempos, VCD, glucosa, lactato). No se calculo ningun shift.
- NISTCHO (Schapertons et al. 2026): el promedio de lactato por condicion y por
  tiempo de muestreo (72, 120, 168, 216, 240 y 264 h) y el numero de puntos de
  tiempo. Por eso NISTCHO NO puede ser confirmatorio: ya se vio que el lactato
  baja entre 120 y 168 h en varias condiciones.

## Pregunta

¿Un modelo de riesgo diario del shift, entrenado solo con datos de AstraZeneca y
con variables que existen en cualquier laboratorio (edad del cultivo y VCD),
ordena los dias en riesgo mejor que el modelo que usa solo la edad del cultivo,
en cultivos de otro laboratorio, otra escala y otra linea?

Esto no valida el modelo completo (24 variables normalizadas, receta de
temperatura): esas variables no existen en los datos externos.

## Datos

- **Confirmatorio: Ramm et al. 2026** (doi 10.5281/zenodo.20829178, CC-BY).
  12 experimentos (9 batch, 3 fed-batch), 2 reactores por experimento, CHO-K1.
  Se usan las tablas fuera de linea (VCD, lactato, glucosa) de los `.xlsx`.
  La unidad independiente es el **experimento** (los dos reactores comparten
  campana); en todo calculo con incertidumbre se remuestrea por experimento.
- **Secundario, solo exploratorio: NISTCHO** (Schapertons et al. 2026, registro
  Zenodo 18609042, tablas de `data/`). Ver "Analisis exploratorio".

## Etiqueta del shift (se calcula sobre los datos externos con el codigo de AZ)

- Definicion de `analysis/11_definicion_final.py` sin cambios: ultimo dia de
  produccion neta de lactato por celula (q = dL/IVCD negativa 2 intervalos
  seguidos), caida de al menos 15% del lactato suavizado, dia ajustado al
  maximo crudo (+-1), sin termino de dilucion.
- Las funciones se copian sin modificarlas a `validacion_externa/etiqueta_externa.py`
  y se fija su SHA-256 en el commit del paso 2.
- Rejilla diaria: dia d = horas [24(d-1), 24d). Para la etiqueta (que puede usar
  informacion posterior) se interpola linealmente al valor de t = 24d h, solo
  dentro del rango muestreado, sin extrapolar.
- Lactato en g/L, VCD en celulas/mL, tiempo en horas: las unidades se cancelan
  en el signo de q; no se convierte nada.
- **Elegibles:** cultivo con lactato maximo de al menos 0.5 g/L (valor mio, unas
  50 veces el error analitico tipico) y al menos 6 dias de datos. Los demas se
  reportan aparte (sin acumulacion) y se excluyen.
- Cultivos con pico pero sin shift dentro de la ventana: censurados, como en AZ.
- Si el shift cae en el dia 3 o antes, el cultivo se excluye, igual que en AZ.

## Modelo (se reentrena en AZ y se congela)

- Mismo marco que scripts 12, 15 y 22: regresion logistica de riesgo diario
  (una fila por cultivo-dia en riesgo), dia como categorias (d3 a d12+), mismo
  escalado robusto y misma regularizacion elegida por validacion agrupada por
  cultivo en AZ.
- **Variables transferibles** (todas se calculan con datos hasta el dia t, sin
  mirar adelante): vcd_rel = VCD(t) / max VCD(1..t) y dvcd_rel = (VCD(t) -
  VCD(t-1)) / max VCD(1..t). No se usan pH, pCO2, temperatura ni glutamina
  (otras unidades o no medidas).
- **Referencia:** el mismo modelo con solo el dia.
- Los dos modelos se entrenan con los 104 cultivos de AZ, se guardan en un
  archivo y se fija su SHA-256 en el commit del paso 3, antes de abrir los datos
  de Ramm. En Ramm no se reajusta nada: ni coeficientes, ni escalado, ni umbral.
- Se reporta tambien la mejora interna en AZ (validacion agrupada por cultivo,
  IC por bootstrap) de este conjunto reducido, aunque no condiciona la prueba
  externa.
- Las variables de AZ siguen normalizadas min-max; las relativas por cultivo
  (vcd_rel, dvcd_rel) son invariantes a esa transformacion, por eso se eligen.

## Predicciones en Ramm

- Para el dia d, solo la informacion con t <= 24d h: ultimo valor muestreado
  (LOCF, sin interpolar hacia adelante). El VCD del dia es el de la ultima
  muestra de ese dia o anterior.
- Un cultivo contribuye con sus dias en riesgo hasta el dia del shift
  (etiqueta 1 ese dia) o hasta el final de la ventana si esta censurado.

## Criterio de exito, fijado de antemano

- **Medida principal:** AUC del modelo con VCD menos AUC del modelo de solo el
  dia, sobre todos los cultivo-dias elegibles de Ramm.
- **Incertidumbre:** bootstrap por experimento (10 000 remuestreos), IC 95%.
- **Exito:** el limite inferior del IC de la mejora es mayor que 0.
- **Fracaso:** el IC incluye 0 o la mejora es negativa. Se publica igual.
- **No concluyente:** menos de 6 experimentos con shift definido o menos de 10
  cultivos-evento en total. Se reporta que no alcanzo para decidir.
- Se reportan ademas: AUC de cada modelo, Brier de cada modelo, y el dia
  predicho (el de riesgo acumulado mas alto) frente al dia real, con el exacto
  y el +-1 dia, junto a la constante (mediana de AZ) como referencia, porque
  +-1 dia es un criterio flojo.
- Se reporta el desglose batch / fed-batch. AZ es solo fed-batch: en batch el
  shift puede deberse a agotamiento de glucosa, asi que un fracaso solo en
  batch se interpreta como cambio de regimen, no como falla general.

## Analisis secundarios pre-especificados (sin criterio de exito)

1. Detector congelado de la validacion anterior (`src/lactateshift/detect.py`,
   SHA-256 19e46eae..., drop_threshold 0.30) sobre los mismos cultivos de Ramm:
   se reporta su concordancia con la etiqueta del script 11 (dia exacto y +-1).
2. En AZ, sin modelos nuevos: el mismo modelo de riesgo diario con tres
   esquemas de validacion (filas al azar, agrupado por cultivo, dejando fuera
   un grupo de volumen). Se reporta el AUC de cada esquema y su diferencia con
   IC por bootstrap por cultivo. Es un resultado metodologico, no una prueba
   del modelo.

## Analisis exploratorio (no confirmatorio)

1. NISTCHO: lactato solo en 5 tiempos (cada ~48 h) y shifts mezclados con
   agotamiento de glucosa. Se reporta cuantos cultivos tienen una caida de
   lactato entre dos muestras consecutivas y si el VCD ya se aplano. Sin AUC
   de confirmacion.
2. Cualquier otro analisis que se haga con Ramm se marca como exploratorio.

## Lo que no se hara

- Cambiar variables, parametros, regularizacion, umbrales, la definicion de
  shift o el criterio de exito despues de ver resultados.
- Quitar cultivos o experimentos por su resultado.
- Presentar como confirmatorio algo que no este escrito aqui.
- Incluir los archivos de `fuentes/ramm` (228 MB) en el repo. Se citan por DOI.

## Orden de trabajo, para que git lo deje registrado

1. Commit de este archivo.
2. Codigo de etiqueta (`etiqueta_externa.py`) y del modelo transferible; commit
   con el SHA-256 de cada uno.
3. Entrenar en AZ, guardar y fijar el hash del modelo; commit.
4. Solo entonces se calculan las etiquetas y predicciones en Ramm.
5. Resultados y desviaciones (si las hay) en `RESULTADO_externa_v2.md`.

## Enmienda 1 (10 dic 2026, antes de calcular nada en datos externos)

Al escribir el codigo del paso 2 se corrigieron dos frases del protocolo para
que coincidan con lo que hacen los scripts 12 y 15 de AZ. No cambian el
criterio de exito ni ningun analisis.

- La regularizacion NO se elige por validacion: se usa C = 1.0, como en los
  scripts 12 y 15 (sin ajuste de hiperparametros).
- Las variables transferibles son invariantes a la normalizacion min-max de AZ
  porque el minimo de la VCD en AZ es exactamente 0 (verificado), no por la
  transformacion en si.
- El codigo rehusa etiquetar Ramm si no existe `MODELO_HASH.txt` (el modelo
  congelado), para que el orden de trabajo no se pueda saltar sin querer.
- Prueba del codigo de etiqueta: aplicado a las series diarias de AZ reproduce
  exactamente las etiquetas del script 11 (106 de 106 cultivos).
