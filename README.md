# lactateshift

Desarrollado por Arturo Rodriguez.

Que determina el momento del *lactate shift* en cultivos CHO fed-batch, y
si se puede anticipar con un enfoque interpretable.

El **lactate shift** es el momento en que un cultivo deja de producir lactato
netamente y empieza a consumirlo. La acumulacion de lactato baja el pH, obliga a anadir base y sube la
osmolalidad, lo que afecta el crecimiento y la productividad (ver, por
ejemplo, Morrissey et al. 2026, doi:10.1002/bit.70224). Entender que
adelanta o retrasa el cambio es util para controlarla.

Este repositorio tiene dos partes:

1. **`lactateshift`**, un paquete de Python que detecta el shift en cualquier
   serie de lactato y construye variables de una ventana temprana sin dejar
   entrar informacion posterior a ella.
2. **`analysis/`**, un caso de estudio sobre 106 cultivos CHO industriales de
   5 a 500 L: una definicion del shift por celula, un modelo de riesgo diario
   y dos modelos mecanisticos del perfil de lactato.

En corto: el momento del shift se asocia sobre todo con el crecimiento
temprano, y ademas con pH y pCO2. Un modelo de riesgo diario sin variables de
lactato anticipa bien los shifts tempranos y mal los tardios. Usar ese riesgo
como interruptor de una cinetica de lactato mejora el perfil y permite un
pronostico a 2 dias mejor que una referencia simple. Una cinetica sin
interruptor, en la que el propio lactato frena la produccion (la forma del
grupo de Kontoravdi), describe el perfil igual de bien. Todo son
asociaciones en datos normalizados, con las limitaciones que se detallan
abajo.

---

## Instalacion

```bash
git clone https://github.com/zHxise/lactate-shift-cho
cd lactate-shift-cho
pip install -e ".[dev]"        # paquete + tests
pip install -e ".[analysis]"   # + lo necesario para el caso de estudio
```

Requiere Python 3.10 o superior. El paquete depende solo de numpy y pandas.

## Uso

No hace falta ningun dato externo: el paquete genera cultivos sinteticos con
el dia del shift conocido.

```python
from lactateshift import detect_shift, make_synthetic_cultures, detect_shift_batch

# una serie
r = detect_shift(days=[1,2,3,4,5,6,7,8], values=[1,2,4,7,9,6,3,2])
print(r.occurred, r.day)      # True 5.0

# muchas series a la vez, listo para un modelo de supervivencia
series, verdad = make_synthetic_cultures(40, seed=0)
tabla = detect_shift_batch(series, id_col="culture", day_col="day", value_col="lactate")
print(tabla[["occurred", "day", "time"]].head())
```

`time` es el dia del evento cuando ocurrio y el dia de censura cuando no, que
es exactamente lo que piden `lifelines` o `scikit-survival`.

Para probarlo con **tus propios datos**, guarda un CSV con columnas
`culture`, `day` y `lactate` (una fila por cultivo y dia, dias enteros desde 1)
y corre:

```bash
pip install matplotlib          # solo para las figuras
python examples/detectar_en_mi_csv.py examples/ejemplo_cultivos.csv
```

Imprime el dia del shift de cada cultivo y guarda una figura por cultivo con
la curva y el dia marcado. `examples/ejemplo_cultivos.csv` trae cultivos
sinteticos para ver el formato. Acepta tambien el CSV que guarda Excel en
espanol (punto y coma y coma decimal), y si el archivo tiene un problema
(una letra en lugar de un numero, dias repetidos, columnas con otro nombre)
dice cual y en que fila. Tambien avisa si un cultivo tiene una medicion muy
baja y aislada, que podria crear un shift falso (ver Limitaciones).

Variables predictoras de una ventana temprana:

```python
import pandas as pd
from lactateshift import early_window_features

# dos cultivos inventados, en formato largo: una fila por cultivo y dia
datos = pd.DataFrame({
    "culture": ["A"] * 5 + ["B"] * 5,
    "day":     [1, 2, 3, 4, 5] * 2,
    "lactate": [0.5, 1.0, 1.8, 2.6, 3.0,   0.4, 0.7, 1.1, 1.4, 1.6],
    "glucose": [5.0, 4.6, 4.1, 3.5, 3.0,   5.0, 4.8, 4.5, 4.2, 4.0],
    "vcd":     [0.3, 0.6, 1.1, 1.8, 2.4,   0.3, 0.5, 0.8, 1.1, 1.4],
    "scale":   [5] * 5 + [50] * 5,
})

X = early_window_features(
    datos, id_col="culture", day_col="day",
    value_cols=["lactate", "glucose", "vcd"],
    window=4,                          # solo los dias 1 a 4
    ratios=[("lactate", "vcd")],       # cocientes al cierre de la ventana
    static_cols=["scale"],             # constantes conocidas desde el inicio
)
print(X[["lactate_last", "lactate_slope", "lactate_over_vcd", "scale"]])
```

Nada de lo que devuelve depende de un dato posterior al dia 4 ni de otras
series del conjunto. Lo que falta por completo queda `NaN` a proposito: la
imputacion pertenece al pipeline de modelado, donde se ajusta solo con el
fold de entrenamiento.

## Como funciona la deteccion

Hay shift en el primer dia `t` tal que:

1. la derivada de la serie suavizada es negativa durante `n_consecutive` dias
   a partir de `t`, y
2. el valor cae desde `t` al menos `drop_threshold` veces su valor, **antes**
   de que la serie vuelva a superarlo.

La condicion 2, con esa restriccion, descarta las caidas que se recuperan
antes de alcanzar el umbral.

El punto `t` es siempre un **maximo local** de la serie suavizada (en una
meseta, su ultimo punto). No se impone: se sigue de la regla. Si `t`
estuviera en plena bajada, el punto anterior tambien cumpliria las dos
condiciones con una caida mayor y habria sido elegido primero. Hay un test que
lo comprueba sobre cientos de series aleatorias.

**Lo que la regla no hace:** una caida profunda que despues se revierte **si**
cuenta como shift. Es a proposito (en cultivos reales el cambio a consumo
suele ser reversible y el lactato vuelve a subir en fase tardia), pero
significa que la regla detecta *el inicio de un descenso sostenido y profundo*, no *un cambio
de regimen permanente*. Tampoco filtra por amplitud absoluta salvo que se le
pase `min_peak`: sin ese parametro, una serie que oscile cerca de cero puede
producir una caida relativa del 30% que es solo ruido analitico.

**Por que el primer maximo local y no el maximo global.** Una parte de los
cultivos hace el shift, consume lactato varios dias y despues vuelve a
producirlo al final hasta superar el pico inicial. Una regla anclada en el
maximo global marca esos cultivos como "sin shift", lo cual es falso: el shift
ocurrio, solo fue reversible. En el caso de estudio, con los mismos
parametros, la regla del maximo global detecta 76 de 106 cultivos y la del
primer maximo local 101. El problema se encontro al graficar las curvas.

**Correccion del desplazamiento del suavizado.** Una media movil centrada
corre el maximo hacia el lado donde la curva es mas suave. Con
`refine_peak=True` (por omision) el dia se reajusta al maximo de la serie sin
suavizar, dentro de un dia, lo que corrige en cualquiera de los dos sentidos.

- En los cultivos sinteticos de `lactateshift.datasets`, donde el dia real se
  conoce, el sesgo medio pasa de −0.93 a −0.21 dias y los aciertos exactos del
  9.6% al 82.7% (400 cultivos, 10 semillas; detecta el 97.2% de los shifts y
  no da falsos positivos). Con la semilla 1: de −0.91 a −0.18 dias, de 3/34
  a 29/34 aciertos exactos.
- En los datos reales el refinamiento mueve el dia en 40 de 101 cultivos:
  31 hacia atras y 9 hacia adelante.

Los sinteticos tienen una subida que se aplana y una caida brusca, asi que
ahi el suavizado corre el maximo hacia atras. En los cultivos reales pasa lo
contrario con mas frecuencia: la caida suele ser mas lenta que la subida.
**Los sinteticos no reproducen la forma de los cultivos reales**: sirven para
verificar el detector, no para describir cultivos. La validacion sintetica se
reproduce con `python examples/validar_detector_sintetico.py`.

## Validacion externa del detector

¿El detector encuentra el mismo dia que declaran los autores de articulos
publicados? Se probo con 9 curvas de 3 fuentes ajenas al dataset del caso de
estudio (Becker et al. 2019, Yin et al. 2025 y la tesis de Lularevic 2019),
con un protocolo fijado en git antes de buscar datos
(`validacion_externa/PROTOCOLO.md`): detector congelado por su huella,
criterio de exito de al menos 80% de aciertos con tolerancia de un dia, y
commits separados para las curvas, las detecciones y las respuestas de los
autores.

**Resultado: 7 de 9 aciertos (78%, IC 95% 40-97%). No cumple el criterio
fijado de antemano.**

| Lo que declaran los autores | Curvas | Aciertos |
|---|---|---|
| El dia del maximo | 4 | 4, todos en el dia exacto |
| Que no hubo shift | 3 | 3 |
| El inicio del consumo, con una caida suave | 2 | 0 |

Los dos fallos tienen la misma causa: el lactato bajo, pero menos del 30% que
exige la regla (16% en una curva y 25% en la otra, en la serie suavizada). El
detector es conservador: marca los shifts claros en el dia correcto y no marca
los suaves. No se cambio ningun parametro despues de ver esto.

Con 9 curvas el intervalo es ancho, cuatro de ellas vienen de la misma tesis,
y la extraccion no fue ciega: hubo que leer el texto de los autores para saber
si el articulo cumplia los criterios. Detalle, citas y desviaciones en
`validacion_externa/RESULTADO.md`.

## Validacion externa del modelo de riesgo (dic 2026) y referencias

Con el protocolo fijado en git antes de calcular nada (`validacion_externa/PROTOCOLO_externa_v2.md`),
se probo el componente transferible del modelo de riesgo diario (dia + VCD relativa, entrenado solo con AZ y
congelado con su SHA-256) en los datos abiertos de Ramm et al. (24 cultivos CHO-K1 de 12 experimentos).
**Resultado: fracaso segun el criterio fijado.** La mejora de AUC sobre usar solo el dia fue -0.016
(IC 95% -0.075 a +0.028, bootstrap por experimento) con 11 eventos, todos batch. No valida ni refuta el modelo
completo, cuyas variables no existen en esos datos. Detalle y desviaciones en
`validacion_externa/RESULTADO_externa_v2.md`.

Referencias que suele pedir un revisor, tambien con protocolo previo
(`validacion_externa/PROTOCOLO_referencias_az.md`, resultados en `RESULTADO_referencias_az.md`), en AZ con
validacion por cultivo: el modelo sin lactato (AUC 0.943) supera a un operador que mira el lactato medido hasta
hoy (0.841, diferencia -0.102, IC -0.136 a -0.070); agregar el lactato a ese modelo no cambia nada (-0.001); y una
caja negra (gradient boosting) no lo mejora dentro de la plataforma (+0.009, IC -0.008 a +0.025) y se degrada mas
al dejar fuera un grupo de volumen (0.875 contra 0.927). Separar por filas al azar en vez de por cultivo no
infla este modelo (0.947 contra 0.943).

## El caso de estudio

**Pregunta:** ¿que determina el momento del lactate shift y el perfil de
lactato en cultivos CHO fed-batch, y se puede anticipar 1-2 dias antes con un
enfoque interpretable?

Dataset: 106 cultivos CHO de AstraZeneca, de 5 a 500 L y 9 a 18 dias, con 24
variables de proceso normalizadas min-max (0-1) sobre todo el conjunto y sin
unidades, del material suplementario de Gangadharan et al. (2021). Se usa la
hoja *Raw Data*: la hoja *Gap-Filled* rellena huecos con informacion de dias
posteriores. **El archivo no se distribuye aqui: esta bajo copyright de
Elsevier.** Ver [`data/raw/README.md`](data/raw/README.md) para obtenerlo,
con verificacion por SHA-256.

```bash
python -m pip install -U pip setuptools wheel  # setuptools viejo no compila lifelines
pip install -r requirements-analisis.txt -e .  # versiones fijas del analisis
# en orden numerico y sin saltarse ninguno: cada script escribe tablas que
# los siguientes leen, y outputs/tablas/ viene vacio
python analysis/00_verificar_datos.py         # comprueba el archivo
python analysis/01_exploracion.py
python analysis/02_definicion_evento.py       # etiqueta por concentracion y refine_peak
python analysis/03_features.py                # variables de los dias 1-4
python analysis/04_modelado.py                # regresion, permutacion, Cox, LOSO
python analysis/05_shap.py                    # importancias y ablacion
python analysis/06_respuesta_auditoria.py
python analysis/07_baseline_por_escala.py
python analysis/08_puntos_aislados.py
python analysis/09_receta_temperatura.py      # unos 3-4 min
python analysis/10_tasa_especifica.py         # tasa especifica de lactato por celula
python analysis/11_definicion_final.py        # etiqueta del shift (definicion vigente)
python analysis/12_estado_celular.py          # tabla persona-periodo y modelo de riesgo
python analysis/13_asociaciones_por_grupo.py  # asociaciones por grupo de volumen
python analysis/14_modelo_cinetico.py         # modelo cinetico con parametros globales
python analysis/15_correcciones_auditoria.py  # QC de gases, metricas, temperatura
python analysis/16_reversibilidad_glutamina.py
python analysis/17_modelo1_crecimiento.py     # modelo 1: sin interruptor
python analysis/18_modelo2_dos_estados.py     # modelo 2: dos estados
python analysis/19_figuras.py
python analysis/20_consumo_y_mezcla.py
python analysis/21_modelo_kotidis.py
python examples/validar_detector_sintetico.py  # escribe detector_sintetico.csv
python -m pytest                               # 63 pruebas
pip install -e ".[analysis]"                   # lifelines y shap, solo para 04 y 05
python docs/verificar_readme.py                # cada cifra del README contra las salidas
```

Los scripts 02 a 09 son la primera version del analisis, con otra definicion
y otra pregunta. Se conservan como registro en
[`docs/caso_estudio_v1.md`](docs/caso_estudio_v1.md), y **sus salidas siguen
siendo parte de lo que este README afirma**, asi que el verificador las
necesita: por eso estan en la lista. Los scripts 23 al 42 son los analisis post
hoc de revision y auditoria; se corren despues y no hacen falta para verificar
el README.

### Definicion del evento

Esta definicion no es la del paquete `lactateshift`: el paquete trabaja
sobre la concentracion (y es el que se valido externamente); la del caso de
estudio trabaja sobre la tasa por celula y vive en `analysis/10` y `11`.

El shift es **el ultimo dia de produccion neta de lactato por celula**. Para
cada intervalo entre mediciones se calcula la tasa especifica
q = ΔL / IVCD, donde IVCD es la integral de la densidad de celulas viables en
el intervalo. Hay shift cuando q es negativa dos intervalos seguidos y el
lactato suavizado cae al menos 15%; el dia se ajusta al maximo de la serie
cruda, dentro de un dia.

Por que por celula y no por concentracion: la concentracion mezcla cuanto
produce cada celula con cuantas celulas hay. Un cultivo que crece mucho puede
seguir acumulando lactato aunque cada celula ya haya cambiado de regimen.

La tasa no incluye dilucion por alimentacion, porque el regimen de
alimentacion no esta en el dataset. Con una dilucion supuesta de 2% diario,
98 de 100 dias del shift no cambian; con 5%, 90 de 100 lo conservan
(9 cambian de dia y 1 deja de tener un dia definido).

Resultado: **104 cultivos, 100 con shift y 4 censurados**. C33 y C34 se
excluyen porque nunca acumulan lactato. Dia del shift: mediana 6 (15 cultivos
en el dia 4, 21 en el 5, 31 en el 6, 22 en el 7, 6 en el 8, 4 en el 9 y 1 en
el 11).

Control de calidad de gases, con dos reglas que no usan la etiqueta:

- Las lecturas con pH a mas de 3 rangos intercuartilicos se enmascaran (pH,
  pCO2 y pO2 de ese dia). Son 2: C75 dia 2 y C101 dia 1.
- Un 0 exacto en pCO2 o pO2 se trata como lectura faltante. Hay 89 ceros de
  pCO2 en 40 cultivos y 156 de pO2 en 35, en bloques de dias seguidos,
  mientras que el valor no nulo mas bajo de pCO2 ronda 0.09: son lecturas
  fallidas, no minimos reales.

### Modelo de riesgo diario

Cada dia en que un cultivo todavia no ha hecho el shift es una fila; el
desenlace es si el shift ocurre ese dia. Una regresion logistica con el dia
como categorias estima la probabilidad diaria. Las variables son las
mediciones del propio dia (VCD, glutamina, glutamato, amonio, pH,
osmolalidad, glucosa, pO2, pCO2), el cambio de VCD y la temperatura.
**Ninguna variable de lactato entra al modelo**, para que no aprenda a
reconocer el shift en la propia curva que lo define. La validacion es
agrupada por cultivo: todas las filas de un cultivo caen en el mismo fold.

| Modelo | AUC fuera de fold |
|---|---|
| Solo el dia | 0.815 |
| Dia + mediciones | **0.943** (IC 95% 0.925-0.961) |

Mejora: +0.128 (IC 95% +0.099 a +0.159, bootstrap por cultivo). Con una
alarma en probabilidad ≥0.5, el modelo marca el dia exacto del shift en 56 de
100 cultivos.

El "solo el dia" es el rival correcto: el riesgo sube con los dias en
cualquier cultivo, y un AUC alto puede venir solo de eso. Contra ese rival,
las mediciones agregan informacion.

Donde funciona y donde no:

| Dia | Eventos | En riesgo | AUC dentro del dia |
|---|---|---|---|
| 4 | 15 | 104 | 0.958 |
| 5 | 21 | 89 | 0.961 |
| 6 | 31 | 68 | 0.879 |
| 7 | 22 | 37 | 0.676 |
| 8 | 6 | 15 | 0.407 |

**Anticipa bien los shifts tempranos y mal los tardios.** El AUC dentro de un
dia compara solo cultivos que siguen en riesgo ese dia, asi que no lo infla
el efecto del calendario.

### Que se asocia con el momento del shift

Razon de momios por rango intercuartilico, modelo conjunto (IC 95% por
bootstrap de cultivos; el extremo superior de la VCD es inestable y puede
variar en una unidad entre computadoras). Una razon mayor que 1 adelanta el shift; menor que 1
lo retrasa.

| Variable | Razon de momios | IC 95% | ¿Se sostiene en los 3 grupos de volumen? |
|---|---|---|---|
| VCD | 15 | 11-45 | Si |
| pH | 0.16 | 0.08-0.29 | Si |
| pCO2 | 0.22 | 0.08-0.60 | Si |
| Glutamina | 1.50 | 1.23-2.12 | No (cambia de signo) |
| Amonio | 0.97 | 0.45-0.99 | No |

![Asociaciones](docs/figuras/fig3_asociaciones.png)

- **El crecimiento es la asociacion mas fuerte.** La VCD del dia 3, sola,
  explica R² 0.46 del dia del shift en los 100 cultivos con shift (0.66 en
  los 34 con cambio de temperatura y 0.29 en los 65 sin el).
- **pH y pCO2 mas altos se asocian con un shift mas tardio**, pero no se
  pueden leer como causas. Dentro de cada cultivo, su cambio diario se mueve
  con el del lactato (Spearman −0.38 para pH y −0.49 para pCO2), quiza por el
  control de pH respondiendo al acido; el dataset no dice si el pH se
  controla con CO2 o con base. Aunque el lactato no entra al modelo, estas
  razones de momios pueden reflejar en parte la propia dinamica del
  lactato.
- **Glutamina y amonio no son robustos.** La glutamina sube con el tiempo en
  la mayoria de los cultivos, que no es el patron de agotamiento tipico (una
  linea GS-CHO lo explicaria, pero es inferencia). Un nivel bajo de
  glutamina, con el umbral fijado solo con datos de entrenamiento, no mejora
  el AUC (diferencias menores que 0.003, con IC que incluyen 0) y coincide con
  el shift en 8 de 31 cultivos, al nivel del azar. Ojo: no es una prueba de
  agotamiento: 20 de esos 31 cultivos llegan al nivel bajo en los dias 1-2,
  es decir, empiezan bajos; no caen.

Son asociaciones, no causas.

### El cambio de temperatura no explica el momento

Una version anterior de este analisis decia que el shift ocurre casi siempre
junto al cambio de temperatura (36.5 → 33 °C). **No se sostiene.**

- En los 34 cultivos con cambio de temperatura, el shift cae a ±1 dia del
  cambio en el 82%; por azar, permutando, se espera 67% (p = 0.018). Dentro
  de cada grupo de volumen el azar ya da 70% (p = 0.042).
- En esos mismos 34 cultivos, la VCD del dia 3 explica R² 0.663 del dia del
  shift. El dia del cambio de temperatura solo explica 0.261, y al sumarlo a
  la VCD su coeficiente es 0.023 (IC −0.177 a 0.173): no aporta nada.

En este dataset la receta, el crecimiento y el proceso van juntos y no se
pueden separar.

### El shift es reversible

43 de 100 cultivos vuelven a producir lactato de forma sostenida despues del
shift: q positiva dos intervalos seguidos y una subida de al menos 15% de la
amplitud del propio cultivo, confirmada en los valores crudos. La mediana es
el dia 11. En 31 de esos 43 la VCD ya esta por debajo del 95% de su maximo:
la re-produccion ocurre sobre todo en el declive del cultivo.

La cifra depende de la definicion: va de 43 a 65 de 100. Una version
anterior pedia una subida de 15% relativa al minimo posterior al shift (55
de 100), pero en datos min-max ese minimo es casi cero y 15% de el es ruido.
Sin ningun filtro de subida son 65. En cualquier caso la re-produccion
tardia es frecuente: un modelo con un cambio irreversible describe bien la
fase de crecimiento, pero no el cultivo completo.

### Modelos mecanisticos del perfil de lactato

Se comparan sobre la misma ventana (hasta que la VCD cae por debajo del 85%
de su maximo), con validacion agrupada por cultivo:

- **Modelo 1, sin interruptor.** El lactato se produce en proporcion al
  crecimiento, con un ajuste aditivo por pH y pCO2 del dia anterior, y se
  consume en proporcion al lactato y a las celulas:
  ΔL = α·ΔX⁺ + a_p·ΔX⁺·pH' + a_c·ΔX⁺·pCO2' + β·IVCD − k·L·IVCD.
- **Modelo 2, dos estados.** La misma cinetica, pero la produccion se apaga
  y el consumo se enciende segun F, la probabilidad acumulada de haber hecho
  el shift. F sale del modelo de riesgo diario ajustado solo con los
  cultivos de entrenamiento.
- **Tipo Kotidis, sin interruptor** (seccion siguiente). El propio lactato
  frena la produccion ligada al crecimiento.

En todos, α es propia de cada cultivo: en entrenamiento se ajusta una α por
cultivo, y en un cultivo nuevo se estima con sus dias 1-4 y se encoge hacia
la media (Bayes empirico). Una version anterior usaba una sola α para todos
los cultivos de entrenamiento; la auditoria mostro que asi los
parametros compartidos absorben diferencias entre cultivos y todos los
modelos quedaban en desventaja.

**Los modelos usan la VCD medida**, asi que el perfil completo es una
reconstruccion explicativa, no un pronostico. El pronostico verdadero a 2
dias se reporta aparte, con la VCD extrapolada.

| Modelo | RMSE del perfil | RMSE a 2 dias |
|---|---|---|
| Perfil promedio (referencia) | 0.0636 | 0.0428 |
| Modelo 1, sin interruptor | 0.0520 | 0.0366 |
| Modelo 2, riesgo solo del dia (control) | 0.0486 | 0.0358 |
| **Modelo 2, dos estados** | **0.0452** | **0.0326** |
| Modelo 2 con el shift real | 0.0426 | 0.0314 |

![Comparacion de modelos](docs/figuras/fig5_comparacion_modelos.png)

- **El interruptor informado por las mediciones mejora al modelo 1**:
  −0.0068 en el perfil (IC 95% −0.0090 a −0.0047) y −0.0039 a 2 dias (IC
  −0.0051 a −0.0029). Cumple la regla de decision fijada antes de correrlo.
- **Con un riesgo que solo conoce el dia**, la mejora sobre el modelo 1 es
  menor y no concluyente: −0.0034 (IC −0.0069 a 0.0003).
- **El interruptor no usa mediciones posteriores al dia de partida** (salvo
  la receta de temperatura programada del dia siguiente, valido solo si el
  dia del cambio de temperatura estaba fijado de antemano): con
  las mediciones del dia siguiente congeladas, el error a 2 dias queda en
  0.0340 y sigue mejor que el modelo 1 (−0.0026, IC −0.0037 a −0.0016). La
  cinetica si usa la VCD observada; para eso esta el pronostico de abajo.
- Sin pH, pCO2 ni osmolalidad en el riesgo, el perfil queda en 0.0442.
- Donde va el pH (interruptor o cinetica) no se puede decidir: 0.0334 y
  0.0326 a 2 dias.
- **En la serie completa**, incluido el declive y la re-produccion tardia,
  ninguna ventaja es clara en el perfil (modelo 2 −0.0067, IC −0.0146 a
  0.0005); a 2 dias el modelo 2 si mejora un poco (−0.0029, IC −0.0050 a
  −0.0009).

**Pronostico verdadero a 2 dias.** Desde el dia 4 en adelante, sin conocer
la VCD futura (se extrapola en linea recta con los dos ultimos dias) y con
el interruptor congelado:

| Metodo | RMSE a 2 dias |
|---|---|
| Lactato de hoy + incremento medio de entrenamiento | 0.0448 |
| Modelo 1, VCD extrapolada | 0.0427 |
| **Modelo 2, VCD extrapolada** | **0.0362** |
| Modelo 2, VCD observada (referencia) | 0.0358 |

El modelo 2 le gana a la referencia simple (−0.0086, IC −0.0119 a −0.0054)
y casi no pierde nada por no conocer la VCD futura. El modelo 1 no le gana
(−0.0021, IC −0.0055 a 0.0012). Esto es lo mas cercano al objetivo de
anticipar 1-2 dias, y vale desde el dia 4.

**El dia del shift.** Acertar a ±1 dia es un criterio flojo: 70 de los 95
shifts dentro de la ventana caen en los dias 5 a 7, y predecir siempre el
dia mediano ya acierta 74%. Un cultivo sin shift simulado cuenta como fallo:

| Metodo | Dia exacto | A ±1 dia |
|---|---|---|
| Siempre el dia mediano de entrenamiento | 29% | 74% |
| Modelo 1, sin interruptor | 44% | 83% |
| Modelo 2, riesgo solo del dia (control) | 48% | 92% |
| Riesgo diario solo (primer dia con F ≥ 0.5) | 59% | 94% |
| Modelo 2, dos estados | 59% | 93% |

El modelo 2 fecha el shift igual que el riesgo diario por si solo; su dia
simulado coincide con el del riesgo en 75% de los cultivos. El momento lo
aporta el modelo de riesgo; la cinetica aporta la forma del perfil.

**Forma del consumo (script 20).** Despues del shift, la tasa de consumo por
celula sube solo debilmente con el lactato dentro de cada cultivo (Spearman
mediana 0.26), y es parecida mientras el lactato esta por encima de un
cuarto de su pico (mediana 0.048 a 0.062); se detiene cerca del final
(−0.002). Se probo un consumo saturable con piso,
q·(L − L*)⁺/(K + (L − L*)⁺)·IVCD, eligiendo K y el piso L* solo con los
cultivos de entrenamiento (el primer orden compite en la misma rejilla):

- Fue elegida sobre el primer orden en el ajuste de entrenamiento de los 5
  folds, con L* entre 0.03 y 0.04 y K entre 0.02 y 0.05
  (unidades normalizadas; L* no es una concentracion: puede ser agotamiento
  o un limite del analisis).
- Con el shift real y reiniciando desde el lactato observado ese dia, mejora
  el error despues del shift en −0.0071 (IC −0.0090 a −0.0052). Con F
  predicho, −0.0044 (IC −0.0067 a −0.0018), y el perfil del modelo 2 baja de
  0.0452 a 0.0422. **Se adopta como variante exploratoria** (post hoc: el
  piso y la estimacion por cultivo se eligieron durante la auditoria de la
  tarea 7).
- Con este consumo, el control con riesgo solo del dia ya no queda
  claramente peor que el modelo 2 (+0.0026, IC −0.0017 a 0.0072).
- Promediar trayectorias con cambio brusco en lugar de mezclar tasas con F
  no cambia nada (+0.0007, IC 0.0004 a 0.0011), pero en esta clase de modelos
  las dos formas dan casi lo mismo por construccion: la prueba no sirve para
  decidir como interpretar F.

**Un disparador interno: la forma de Kotidis et al. (2019,
doi:10.1002/bit.26960) (script 21).** En
la cinetica del grupo de Kontoravdi no hay interruptor externo: el propio
lactato frena la produccion ligada al crecimiento, (1 − L/Lacmax1), y por
encima de Lacmax2 activa el consumo. En nuestro balance, el termino de
consumo de esa forma es el del modelo 1; lo nuevo es un parametro, c, que
mide cuanto frena el lactato la produccion ligada al crecimiento.

- **Entre cultivos y dentro de cultivos dan signos opuestos.** Con una sola
  α para todos, c sale negativo (−1.771): los cultivos que producen mas
  lactato por celula tambien acumulan mas. Con α propia de cada cultivo,
  c = 2.636: dentro de un cultivo, la produccion por celula nueva baja a
  medida que sube el lactato. Una prueba sin modelo es compatible con eso,
aunque tiene sesgo negativo por el ruido de medicion del lactato: antes del
  shift, el lactato producido por unidad de crecimiento baja con el lactato
  (Spearman mediana −0.51, negativo en 80% de 76 cultivos). Una version
  anterior de este analisis concluyo lo contrario por usar una sola α; la
  auditoria lo detecto.
- **Sin interruptor externo, la forma tipo Kotidis no se distingue del
  modelo 2 en el perfil** (las dos con consumo de primer orden): 0.0440
  contra 0.0452 (diferencia −0.0012, IC −0.0038
  a 0.0015), y mejor que el modelo 1 (−0.0079, IC −0.0103 a −0.0058). Fecha
  el shift algo peor (56% exacto, 86% a ±1 dia).
- **No es solo el paso del tiempo**: si el freno se pone con el dia del
  cultivo o con la IVCD acumulada en lugar del lactato, el perfil queda en
  0.0493 y 0.0511.
- **Las dos ideas se suman**: el modelo 2 con el freno por lactato llega a
  0.0372 (−0.0080 contra el modelo 2, IC −0.0108 a −0.0054). Es exploratorio.

**Cautela.** Lo de esta seccion es post hoc: el estimador por cultivo y las
variantes se eligieron durante una auditoria, despues de ver los datos, asi
que los intervalos son optimistas. Es una asociacion: el lactato puede estar
representando otras cosas que se acumulan con el, como la base anadida y la
osmolalidad o el amonio. No contradice a Kotidis ni lo confirma: su termino
de glucosa consumida no se puede usar aqui porque la glucosa esta controlada
y no hay datos de alimentacion. Hay que confirmarlo con otros datos.

**Trabajos cercanos.** La idea de que las covariables mejoran el momento de
un cambio de fase frente al tiempo solo ya esta publicada: Wang, Harcum y
Xie (2026, Biotechnol Bioeng, doi:10.1002/bit.70205) y COSMIC-dFBA
(Gopalakrishnan et al. 2024, Metab Eng, doi:10.1016/j.ymben.2024.02.012).
Lo de este trabajo es mas acotado: un conjunto industrial de 100 cultivos con
validacion agrupada, un control explicito de estructura y la formulacion como
riesgo diario. Ademas, una forma con disparador interno (el freno por
lactato de Kotidis et al. 2019, doi:10.1002/bit.26960) no se distingue del
interruptor externo en el perfil (post hoc; con consumo de primer orden en
ambos), aunque fecha el shift algo peor.

**Revision independiente.** Estos resultados incorporan dos auditorias
independientes (scripts 15 a 21). La primera encontro dos errores en la
estimacion de α, el segundo paso del error a 2 dias usando mediciones
futuras, el criterio de ±1 dia demasiado flojo, los ceros de pCO2 y pO2 y la
regla de re-produccion relativa a un minimo casi nulo. La segunda encontro
que ajustar una sola α para todos los cultivos invertia el signo del freno
por lactato y perjudicaba a todos los modelos, que el argumento de "los
datos prefieren desplazamiento 0" era circular (ahora el piso del consumo se
elige en entrenamiento) y que la prueba de mezcla de trayectorias no podia
discriminar. Todo esta corregido arriba. Ninguna encontro fuga de la
etiqueta.

## Analisis anadidos en revision (scripts 23 a 38)

Estos analisis se corrieron DESPUES de congelar el proyecto, a peticion de
revision. No estaban en ningun protocolo previo, asi que son post hoc y se
reportan como tales en el manuscrito y en el Material suplementario S1.

- `23_sensibilidad_definicion.py`: el umbral de caida del 10% al 30% y la
  ventana cinetica. Entre 10% y 30% ningun cultivo cambia de dia.
- `24_referencias_pronostico.py`: tres referencias del pronostico a 2 dias y un
  control negativo.
- `25_metricas_evento.py`: calibracion, curva de decision, indice C en tiempo
  discreto y los 24 coeficientes del modelo.
- `26_rival_receta.py`: el rival de Zalai et al. (2015), dia + distancia al
  cambio programado de temperatura. AUC 0.745 desde el dia 4.
- `27_parsimonia_y_rivales.py`: la escalera de parsimonia, el AUC dentro del dia
  y el rival de solo pH. Con 4 variables se alcanza al modelo de 23.
- `28_pregunta_operativa.py`: al final del dia 4, que cultivos seguiran
  produciendo lactato el dia 7. AUC 0.828, VPP 0.667 marcando el 30%.
- `29_parametros_cineticos.py`: parametros del modelo con interruptor, su
  identificabilidad y la cota de la constante de freno en g/L.
- `30_rivales_operativos.py`: los rivales que el operador ya tiene para esa
  misma pregunta. La VCD del dia 4 sola llega a 0.734 y el modelo no le gana de
  forma concluyente (+0.094, IC -0.022 a +0.212).
- `32_consecuencia_titulo.py`: el dia del shift contra el titulo final del
  anticuerpo, que esta en el mismo archivo. **Resultado negativo**: la
  asociacion cruda es 0.278 (IC 0.072 a 0.473), cambia de signo entre grupos de
  volumen (-0.668 en uno, +0.509 en otro) y cae a **0.038 (IC -0.191 a 0.268)**
  al descontar la duracion del cultivo y el grupo. Al puntaje del dia 4 le pasa
  igual: -0.238 crudo, +0.016 ajustado. Es un efecto de Simpson del producto, la
  escala y la duracion. **Dentro de una plataforma, el dia del shift no lleva
  informacion consistente sobre el rendimiento del lote.**
- `31_benchmark_externos.py`: la evaluacion comparativa. Siete hipotesis
  publicadas sobre que anticipa el shift, reimplementadas como formas reducidas
  con las variables de este conjunto y corridas por el protocolo identico.

### El AUC dentro del dia y el sesgo de estratificacion

El AUC dentro del dia es el AUC incidente de Heagerty y Zheng (2005) calculado
sobre el conjunto en riesgo de cada dia y promediado con peso = eventos. Es la
unica metrica en la que un modelo con covariables y un rival de solo calendario
se miden igual: el calendario es constante dentro de un dia, asi que su valor
verdadero es 0.5 exacto por empates. Fuera de fold eso deja de cumplirse, y no
porque el modelo aprenda nada: es el sesgo de estratificacion que Parker et al.
(2007) describieron para validacion cruzada en datos de senal baja. Por eso
esta metrica sirve ademas de MEDIDOR del sesgo.

### Resultado del benchmark (script 31)

| Entrada | Parametros | AUC desde el dia 4 | AUC dentro del dia, fuera de fold | AUC dentro del dia, todos los datos | Sesgo |
|---|---|---|---|---|---|
| B0_calendario (referencia del protocolo) | 11 | 0.664 | 0.178 | 0.500 | 0.322 |
| B1_Zalai2015_receta_pH_T | 14 | 0.712 | 0.332 | 0.533 | 0.200 |
| B2_Li2026_pH | 13 | 0.772 | 0.644 | 0.693 | 0.049 |
| B3_Okamura2024a_O2_glutamina | 15 | 0.720 | 0.554 | 0.657 | 0.103 |
| B4_Kotidis2019_freno_lactato | 13 | 0.700 | 0.524 | 0.630 | 0.106 |
| B5_Sietaram2025_glucosa | 13 | 0.706 | 0.468 | 0.590 | 0.122 |
| B6_Torres2024_glutamina | 13 | 0.688 | 0.364 | 0.578 | 0.214 |
| B7_BenYahia2016_quiebre_segmentado | 0 | 0.622 | 0.623 | 0.623 | 0.000 |
| B8_este_trabajo_4var | 14 | 0.900 | 0.783 | 0.816 | 0.034 |
| B9_este_trabajo_23var | 24 | 0.898 | 0.823 | 0.875 | 0.052 |

El sesgo de estratificacion NO es una constante: va de 0.000 a 0.322 y crece
cuanta menos informacion propia del cultivo lleva la entrada. La regla sin
parametros de Ben Yahia et al. (2016) tiene sesgo cero por construccion, porque
no ajusta nada que se pueda dejar fuera, y aun asi llega a 0.623 dentro del dia,
por encima de tres de las senales ajustadas.

Estas no son las implementaciones de esos autores. Ninguno de esos grupos
publico codigo que corra sobre este conjunto, y sus entradas no estan todas
aqui: no hay regimen de alimentacion, ni oxigeno disuelto medido, ni
transcriptoma. Lo que se compara es cada senal publicada bajo un mismo
protocolo, lo que acota lo que esa senal puede hacer con datos diarios y no lo
que el metodo puede hacer con los suyos.

### Advertencia para quien reuse este conjunto

La duracion del cultivo se correlaciona con el titulo final en 0.345 y con el
dia del shift. Cualquier correlacion cruda entre el momento de un evento
metabolico y el titulo, sobre un conjunto con varios productos y escalas, sale
positiva y con intervalo que excluye el cero por esa via. Hay que descontar la
duracion y el grupo antes de leer nada.

### Las dos entradas fieles del benchmark (script 33)

El script 31 corre siete hipotesis publicadas como formas reducidas de riesgo
diario. Dos de ellas se pueden implementar, en cambio, como el algoritmo que sus
autores publicaron, y eso hace el script 33.

Ben Yahia et al. (2016) NO ajustan el lactato contra el tiempo, como suponia una
version anterior de este repositorio: ajustan las tasas metabolicas especificas
contra la tasa especifica de crecimiento mu, con los quiebres en el espacio de
mu (su ecuacion 9), el numero de quiebres resuelto por una prueba F al 95% y la
restriccion de que los quiebres disten mas de 0.2 por dia. Reimplementado asi,
con los quiebres estimados solo en los pliegues de entrenamiento:

| Version | AUC dia >= 4 | AUC dentro del dia | Parametros |
|---|---|---|---|
| Lactato contra tiempo (mal etiquetada) | 0.622 | 0.623 | 0 |
| Su forma real, quiebres en mu | 0.715 | 0.646 | 5 |

La version vieja subestimaba a un competidor. Ademas, su procedimiento eligio
dos quiebres, o sea tres fases metabolicas, en 23 de 25 pliegues: el mismo
numero que ellos reportan, sobre un conjunto industrial que nunca vieron. Como
la VCD de este conjunto esta normalizada sobre todos los cultivos, la mu
calculada a partir de ella es un proxy monotono y no la tasa especifica real,
asi que sus quiebres publicados de 0.54 y 0.08 por dia no se transfieren.

Li et al. (2026) detectan el interruptor con una REGLA, su ecuacion (14): el
primer instante en que la derivada del pH suavizado supera un umbral. Con el pH
diario de este conjunto la regla da 0.538 desde el dia 4, y su senal dentro de
una regresion de riesgo da 0.772. Las dos cifras juntas ACOTAN su metodo entre
0.54 y 0.77 en lugar de calificarlo: ellos leen pH cada 30 segundos.

El script 33 mide tambien el peso del promedio temporal. Heagerty y Zheng (2005)
muestran que el peso que hace que el promedio sea igual al indice de
concordancia es 2 f(t) S(t); este repositorio promedia con peso igual a los
eventos de cada dia, que es proporcional a f(t) y omite S(t). Con el peso de
ellos el modelo completo da 0.889 en vez de 0.823 y el rival del calendario
0.201 en vez de 0.178, de modo que el sesgo de estratificacion es 0.299 y no
0.322. El peso que se reporta es el conservador.

Salidas: `outputs/tablas/33_benchmark_fiel.csv`, `33_peso_metrica.csv`,
`33_quiebres_ben_yahia.csv`.

### Validacion anidada y los dias sin eventos (script 34)

Dos objeciones de revision que faltaban.

La primera: el modelo de cuatro variables es el maximo de varios escalones
evaluados sobre los mismos pliegues cuya metrica se reporta. El script 34 repite
todo el procedimiento de forma anidada: en cada uno de los 25 pliegues externos
el escalon se elige con otra validacion cruzada hecha solo con los cultivos de
entrenamiento. El procedimiento anidado da **0.900** desde el dia 4 contra
**0.901** del mejor escalon fijo, diferencia **+0.001 (IC -0.012 a +0.017)**: el
optimismo de la seleccion es menor que el ancho de cualquier intervalo de este
trabajo. Lo que la eleccion interna no hace es senalar exactamente cuatro
variables: eligio dia + VCD + dVCD + pH en 5 de 25 pliegues, esas mas pCO2 en 9,
mas osmolalidad en 6 y el modelo completo en 5. La escalera deja de pagar entre
cuatro y seis variables.

La segunda: **ningun cultivo gira el dia 2, el 3, el 10, ni el 12 o despues**.
La referencia del dia y los indicadores d3, d10 y d12p no acumulan ningun
evento, asi que sus coeficientes son el valor que la penalizacion L2 le asigna a
un nivel del que la verosimilitud no dice nada, y un intervalo que ahi excluya
el 1 es un artefacto de la penalizacion y no evidencia de riesgo. No se pueden
leer como razones de momios. La prediccion no depende de ellos: colapsarlos en
vecinos que si traen eventos mueve el AUC desde el dia 4 en -0.004 y el AUC
dentro del dia en +0.002.

Salidas: `outputs/tablas/34_anidada.csv`, `34_dias_eventos.csv`,
`34_dias_colapsados.csv`.

### De donde sale el sesgo de estratificacion (script 35)

Un revisor objeto que el 0.322 del rival de solo calendario es un artefacto
determinista del diseno de validacion y no una propiedad de estos cultivos, y
que lo que generaliza es la dependencia y no el numero. **Tenia razon.**

Dentro de un dia el calendario predice lo mismo para todo cultivo en riesgo, asi
que la unica fuente de varianza intra-dia fuera de fold es la perturbacion de
dejar un cultivo fuera: su propio evento sale de la frecuencia de entrenamiento
de su dia, su riesgo baja, y el ordenamiento queda anticorrelacionado por
construccion.

El script 35 lo simula. La parte C genera el dia del evento cultivo por cultivo
desde los riesgos diarios observados, de modo que el conjunto en riesgo se
encoge como en los datos reales, y lo califica con el estimador del propio
protocolo. **No entra ninguna medicion en ningun lado.**

| Origen | AUC intra-dia | Sesgo |
|---|---|---|
| Rival del protocolo, datos reales | 0.178 | 0.322 |
| Simulacion con evento absorbente, mismo diseno | 0.159 (DE 0.027) | 0.341 |
| Simulacion con la etiqueta permutada dentro del dia | 0.339 | 0.161 |

La simulacion reproduce el valor observado dentro de una desviacion estandar. De
que depende: el sesgo crece de forma monotona con la finura de la particion
(0.053 con 2 pliegues, 0.161 con 5, 0.235 con 10, 0.324 con 20) y baja conforme
suben los eventos por dia (0.365 con la decima parte de los eventos, 0.263 con
un cuarto, 0.202 con la mitad, 0.169 con todos).

La diferencia entre 0.161 y 0.322 tambien dice algo: permutar la etiqueta dentro
de un dia deja en riesgo a cultivos que ya giraron y rompe el caracter
absorbente del evento. Aproximadamente la mitad del sesgo viene de perder el
propio evento de la frecuencia de entrenamiento, y la otra mitad de que el
conjunto en riesgo se encoge con ese evento.

**Lo que hay que llevarse no es 0.322 sino el procedimiento**: cualquier estudio
puede simular su propio sesgo, en unas veinte lineas, antes de ver sus datos.

Salidas: `outputs/tablas/35_sesgo_simulado.csv`, `35_sesgo_prediccion.csv`.

### Cuanto fuga el preprocesamiento (script 36)

Un revisor objeto que tres pasos de preprocesamiento se ajustan sobre todo el
conjunto, lo que contradice la tesis del trabajo. Medido:

**Lo que resulto FALSO.** El escalado por rango intercuartilico y la imputacion
por mediana NO estaban fuera de los pliegues: viven dentro de `modelo_robusto()`,
que es un Pipeline de scikit-learn, y ese Pipeline se ajusta con `pp.iloc[tr]` en
cada pliegue. Sacarlos a proposito (ajustar imputador y escalador una sola vez
con todo el conjunto) cambia el AUC desde el dia 4 en **+0.0001** y el AUC dentro
del dia en **-0.0004**. El propio README y el manuscrito afirmaban lo contrario:
ese era el error, no el codigo.

**Lo que resulto cierto y ya esta medido.**

1. El enmascarado de gases calculaba las cercas de 3 IQR del pH con todo el
   conjunto. Estimandolas solo con los cultivos de entrenamiento de cada pliegue,
   los dos AUC quedan **iguales a cuatro decimales**; las cercas por pliegue van
   de 0.907 a 0.930 en unidades normalizadas.
2. La ventana cinetica NO miraba el futuro: el script 17 corta con el maximo de VCD
   visto hasta cada dia, no con el de la serie completa. Las dos definiciones
   terminan el mismo dia en 100 de 106 cultivos (ver script 40).
3. La normalizacion min-max de la fuente, sobre los 106 cultivos, no tiene
   arreglo: el dataset llega asi.

Salidas: `outputs/tablas/36_fuga_preprocesamiento.csv`, `36_ventana_prospectiva.csv`.

### El sesgo de estratificacion se quita entero (script 37)

**El resultado mas fuerte de la ronda 8.** Parker, Gunter y Bedo (2007), el
articulo que este trabajo cita como fuente del sesgo de estratificacion,
concluye que el sesgo nace de JUNTAR en una sola estimacion las predicciones
excluidas de todos los pliegues, y que promediar la estimacion de cada pliegue
lo evita. Este trabajo las juntaba, que es lo que hace el campo, y nunca
reportaba la version promediada.

Calculando el mismo AUC dentro del dia dentro de cada pliegue y promediandolo
sobre los 25:

| Modelo | Junto (lo que reporta el articulo) | Promediado por pliegue |
|---|---|---|
| Completo (23 variables) | 0.8232 | 0.8538 |
| Rival de calendario | 0.1781 | **0.5000** |

El rival de calendario cae exactamente en 0.5000, que es su valor por
construccion. **El sesgo de 0.322 se quita entero**, con un estimador que no
cuesta nada mas. Y promediar no aplana la comparacion: el modelo informativo
sube 0.031 mientras el que no informa cae donde le toca.

Eso convierte la seccion 4.1 de un diagnostico ("simule su propio sesgo") en una
receta ("promedie dentro de los pliegues en vez de juntarlos"), que es mas
fuerte, mas barata y mas facil de adoptar.

### La cifra de la dilucion estaba bien; el repositorio induce a leerla mal

Dos revisores independientes concluyeron que el "98 de 100 dias del shift no
cambian con 2% de dilucion" era falso, porque
`shift_por_tasa_resumen.csv` dice `mismo_dia` = 53. **La cifra del texto es la
correcta**: sale de `etiquetas_evento_tasa.csv`, que es la etiqueta del
manuscrito (el dia por tasa ya ajustado al maximo crudo), donde `dia_D0.02`
coincide con `dia_D0.00` en 98 de 100 cultivos y `dia_D0.05` en 90 de 99.

Lo que si esta mal es el repositorio, y que dos revisores cayeran en la misma
trampa por separado lo prueba:

1. `shift_por_tasa.csv` guarda `dia_q_D*`, el dia por tasa SIN el ajuste al
   maximo crudo. Es un paso intermedio, no la etiqueta del articulo, y el
   nombre del archivo no lo dice.
2. Las columnas que se llamaban `mismo_dia` y `a_1_dia` no comparan cada dilucion
   contra la version sin dilucion, que es lo que sus nombres sugieren: comparan
   el dia por tasa contra el dia por CONCENTRACION, que es otra definicion. Por
   eso con 0% de dilucion `mismo_dia` ya vale 60 y no 103.

El script 37 calcula las dos y deja dicho cual es cual. Las columnas ya se
renombraron en el script 10: `mismo_dia_que_concentracion` y
`a_1_dia_de_concentracion`.

Salidas: `outputs/tablas/37_dilucion.csv`, `37_promedio_por_pliegue.csv`.

### La dilucion realista y el puntaje operativo (script 38)

**La dilucion, mas alla del 5% y no uniforme.** La sensibilidad publicada supone
una dilucion CONSTANTE y llega hasta 5% diario. En un fed-batch industrial puede
pasar del 5%, y sobre todo no es constante: la alimentacion sigue a la demanda,
asi que crece con el VCD y es casi nula los primeros dias.

Uniforme, el dia del shift se conserva en 98 de 100 cultivos al 2%, 90 de 99 al
5%, 79 de 98 al 7%, 74 de 96 al 10% y 57 de 91 al 15%, con corrimientos de hasta
seis dias en el extremo alto. **La etiqueta es robusta a la dilucion de un
cultivo de laboratorio bien alimentado y no a la de una alimentacion industrial
agresiva**, y eso ahora esta escrito en limitaciones con numero.

Acoplada al VCD como D(t) = D_pico * X(t)/max(X), resulta algo MAS BENIGNA que
una uniforme del mismo pico (75 de 97 contra 74 de 96 con pico de 10%), porque
su promedio sobre el cultivo es menor y pone la correccion despues del maximo de
VCD, donde el lactato ya esta cayendo. O sea que la sensibilidad publicada no es
optimista en la forma, solo en el rango.

Control: la reimplementacion del dia con D = 0 reproduce la etiqueta publicada
en **104 de 104 cultivos**, asi que la diferencia es de la dilucion y no del
codigo.

**El puntaje de la pregunta operativa no es una probabilidad.** El producto de
las probabilidades diarias de no girar, con las mediciones del dia 4 congeladas,
tiene mediana **0.952** mientras que seguia produciendo el **0.416** de los
cultivos: un factor de 2.29, con la mitad central del puntaje entre 0.82 y 0.99.
Ordena bien (AUC 0.828) y no es una probabilidad. El manuscrito ya decia que no
estaba calibrado; ahora dice de que tamano es el desajuste y reserva la palabra
probabilidad para el riesgo diario de la seccion 3.2, que si lo esta.

Salidas: `outputs/tablas/38_dilucion_acoplada.csv`, `38_puntuacion_operativa.csv`.

### Script 39: recalculos de la auditoria (post hoc)

Verifica comparaciones que el articulo ya hacia; no abre preguntas nuevas.

- **Sesgo de estratificacion con la simulacion absorbente** (5 repeticiones):
  0.196 con 2 pliegues, 0.338 con 5, 0.431 con 10 y 0.484 con 20.
- **Sin el ajuste de +-1 dia al maximo crudo** el dia cambia en 41 de 102
  cultivos; la mejora sobre el dia solo baja de +0.233 a +0.184.
- **Completo menos cuatro variables, dentro del dia**: +0.041 (IC -0.021 a +0.113).
- **Sin la receta futura** el modelo no empeora (+0.001 en el AUC desde el dia 4).
- **Promedio por pliegue** en las once entradas del benchmark; el calendario da 0.500.
- **Escalones P4 y P5** con todas las columnas de la Tabla 3 (AUC 0.901 y 0.900).

Salidas: `outputs/tablas/39_*.csv`.

### Script 40: la ventana de las Tablas 6 y 7 (post hoc)

- La ventana publicada coincide con la del maximo hasta la fecha en **104 de 104**
  cultivos, asi que las Tablas 6 y 7 no cambian.
- Lo que si miraba adelante era puntuar solo los origenes con t+2 dentro de la
  ventana. Puntuando todos los dias con la ventana abierta, el modelo 2 le gana a
  la referencia por **-0.0075 (IC -0.0102 a -0.0050)**, contra -0.0086 publicado.

Salidas: `outputs/tablas/40_*.csv`.

### Script 41: comparacion principal, orden de la escalera y repeticiones (post hoc)

- Guarda en CSV las cifras de la comparacion principal, que antes no salian de
  ningun archivo: 0.898 contra 0.727 del dia solo ajustado con todos
  (**+0.171, IC +0.124 a +0.228**).
- Seleccion hacia adelante anidada: **0.902** contra 0.900 de las cuatro variables
  fijas. El pH sale en 25 de 25 pliegues, la VCD en 24 y el cambio de VCD en 3.
- Entre repeticiones: DE 0.007 en el modelo completo. El dia solo saca 0.682 a
  0.699 en una repeticion y 0.664 al promediar las cinco: promediar repeticiones
  agranda el sesgo de estratificacion (de alrededor de 0.14 a 0.32).
- **32 de 43** re-producciones empiezan dentro de la ventana cinetica: el
  interruptor monotono no las representa.

Necesita antes el script 40. Salidas: `outputs/tablas/41_*.csv`.

### Script 42: los signos de alfa y beta (post hoc)

El ajuste publicado exige alfa y beta >= 0. Al soltar beta sale **-0.005** (IC -0.020
a 0.006); al soltar tambien alfa sale **+0.029** (IC 0.014 a 0.056). Los datos no
separan la produccion ligada al crecimiento de la que no lo esta. La ventaja del
modelo 2 en el pronostico a 2 dias se mantiene en los dos casos. El script 14
(`cinetico_parametros.csv`) es otro modelo, sin pH ni pCO2: sus alfas y betas no son
las de la ecuacion (3).

Salidas: `outputs/tablas/42_*.csv`.

## Limitaciones

- **Datos normalizados y sin unidades.** Todo es relativo dentro del
  dataset: no hay umbrales absolutos, y los cocientes entre variables
  normalizadas no tienen sentido fisico. La normalizacion se hizo sobre todo
  el conjunto, una fuga leve e inevitable en el dato de origen.
- **Receta, producto, escala y temperatura estan entrelazados.** No hay llave
  entre las series y la linea celular o el producto, asi que la validacion se
  agrupa por cultivo, no por producto. El desempeno es probablemente
  optimista.
- **104 cultivos heterogeneos.** Cada modelo extra es una oportunidad de
  sobreajuste; por eso las comparaciones se hacen contra rivales fuertes, con
  intervalos por bootstrap de cultivos y reglas de decision fijadas antes.
- **El modelo de riesgo falla en los shifts tardios** (dia 7 en adelante).
- **Los modelos mecanisticos son explicativos**: usan la VCD medida. El
  pronostico verdadero a 2 dias (VCD extrapolada) solo se evaluo desde el
  dia 4.
- **El freno por lactato (script 21) y el consumo con piso (script 20) son
  post hoc**: se eligieron durante una auditoria, despues de ver los datos.
  El freno es una asociacion: el lactato puede representar otras cosas que
  se acumulan con el, y el ruido de medicion puede inflar su tamano.
- **Sin regimen de alimentacion ni dilucion.** La tasa especifica la ignora.
  Con una dilucion supuesta de 2% diario cambian 2 de 100 dias del shift y
  con 5% cambian 9 de 99.
- **Sin marcadores redox** (NAD+/NADH, piruvato): las asociaciones no
  identifican el mecanismo.
- **El fenomeno esta muy estudiado** y su mecanismo sigue en debate (ver,
  entre otros, Schmitt et al. 2019, doi:10.1002/bit.27015). Esto no es el primer trabajo que modela
  o anticipa el shift en CHO; lo que aporta es una definicion por celula, una
  comparacion honesta entre estructuras mecanisticas y la documentacion de lo
  que no funciono.

## Historia del analisis

La primera version del caso de estudio (scripts 02 a 09) usaba otra
definicion del shift (sobre la concentracion) y otra pregunta (predecir el
dia con los dias 1-4). Esta documentada completa, con lo que no funciono, en
[`docs/caso_estudio_v1.md`](docs/caso_estudio_v1.md). El analisis se reviso
varias veces con auditorias independientes; las correcciones que salieron de
ellas estan en los mensajes de commit y en `analysis/15_correcciones_auditoria.py`.

## Tests

```bash
pytest
```

63 tests, ninguno depende del dataset con copyright: todo lo que
verifican se construye en el momento. Cubren el rebote tardio, la caida
profunda reversible, dias faltantes, NaN internos, entradas invalidas (dias
repetidos, no enteros o en cero), la propiedad de maximo local, el
refinamiento del pico en los dos sentidos, que la cuenta de dias medidos no
incluya los rellenados, que la pendiente use solo mediciones reales, que las
variables no cambien al agregar dias posteriores, que los p-valores nunca
sean cero, que los ejemplos de codigo de este README corran tal cual, y que
el script del CSV explique en espanol lo que esta mal en un archivo, y que los
puntos bajos aislados se senalen sin confundir una bajada real ni el ruido
cerca de cero.

## Cita del dataset

> Gangadharan, N., Sewell, D., Turner, R., Field, R., Cheeks, M., Oliver, S.G., Slater,
> N.K.H., Dikicioglu, D. (2021). Data intelligence for process performance
> prediction in biologics manufacturing. *Computers & Chemical Engineering*,
> 146, 107226. https://doi.org/10.1016/j.compchemeng.2021.107226

## Autor

Desarrollado por Arturo Rodriguez (Braulio Arturo Rodriguez Angulo),
Ingenieria Bioquimica, ENCB-IPN.

## Licencia

MIT. El codigo es libre; el dataset del caso de estudio no es mio y no se
redistribuye.
