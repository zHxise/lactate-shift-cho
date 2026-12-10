# Resultado de las referencias en AZ (10 dic 2026)

Protocolo: `PROTOCOLO_referencias_az.md` (commit b52645c). Script fijado antes de correr: commit 8f84ed9.
Se corrio una sola vez, sin cambios. Mismas filas que el modelo del articulo: 557 cultivo-dia, 104 cultivos, 100 eventos.

## Tabla principal (validacion agrupada por cultivo; adelanto de 1 dia)

| modelo | AUC (IC 95%) | AUC grupo de volumen fuera | Brier | pendiente de calibracion |
|---|---|---|---|---|
| R0 solo dia | 0.815 (0.782–0.846) | 0.774 | 0.117 | 1.34 |
| **R1 M3 (modelo del articulo, sin lactato)** | **0.943 (0.925–0.961)** | **0.927** | **0.073** | **1.04** |
| R2 operador, regla sin parametros (−dlac_rel) | 0.709 (0.649–0.768) | 0.720 | n/a | n/a |
| R3 operador, modelo (dia + lactato hasta hoy) | 0.841 (0.807–0.875) | 0.797 | 0.114 | 1.22 |
| R4 M3 + lactato | 0.941 (0.921–0.960) | 0.927 | 0.073 | 1.00 |
| R5 caja negra (boosting, M3 + dia) | 0.952 (0.930–0.972) | 0.875 | 0.065 | 0.93 |

## Contrastes pre-especificados (diferencia de AUC, IC 95% por cultivos)

| contraste | diferencia | IC 95% | lectura (regla del protocolo) |
|---|---|---|---|
| R3 operador con lactato − M3 | −0.102 | −0.136 a −0.070 | el operador **no** supera a M3 |
| R5 caja negra − M3 | +0.009 | −0.008 a +0.025 | limite inferior no > 0.02: la interpretabilidad **no cuesta** desempeno |
| M3 − solo dia | +0.128 | +0.099 a +0.159 | lo ya conocido |
| M3 + lactato − M3 | −0.001 | −0.007 a +0.003 | el lactato medido hasta hoy no agrega nada a M3 |
| R2 regla sin parametros − M3 | −0.233 | −0.293 a −0.174 | |

## Alarmas (primera alarma por cultivo con evento; 100 eventos, 4 censurados)

Umbral 0.5: M3 acierta el dia exacto en 56, 1 dia antes en 11, 2 o mas dias antes en 1 y no alarma en 32;
solo dia: 12, 6, 4 y 78; boosting: 61, 12, 1 y 26. Con umbral 0.3 M3 acierta 52 exactos y no alarma en 15.
De los 4 cultivos censurados, M3 dispara alguna alarma en 3 (umbral 0.5) o en los 4 (0.3): con tan pocos
censurados no se puede estimar bien la tasa de falsas alarmas. Tablas completas en `referencias_az_alarmas.csv`.

## Lectura

- El lactato medido hasta hoy **no reemplaza** al modelo: un operador que mira solo el lactato (AUC 0.71 con la
  regla simple, 0.84 con un modelo) queda muy por debajo de M3 (0.943), y agregar el lactato a M3 no cambia nada.
  Lo que M3 usa (crecimiento, gases, metabolitos, receta) contiene la informacion que anticipa el shift un dia.
- Una caja negra no mejora en la plataforma (0.952 vs 0.943, IC incluye 0) y **se degrada mas al dejar fuera un
  grupo de volumen** (0.875 contra 0.927). Eso respalda elegir un modelo logistico interpretable. Esta
  comparacion por grupo de volumen se reporta como descriptiva (el contraste pre-especificado era dentro de la plataforma).
- M3 esta bien calibrado (pendiente 1.04, intercepto −0.11, Brier 0.073); el modelo de solo dia queda subdispersado (pendiente 1.34).

## Limites a declarar

- Misma poblacion y mismos datos con los que se eligio la forma del modelo: no es validacion externa (esa fue la de Ramm, negativa).
- 42 valores de lactato faltantes en las filas se imputaron con la mediana del fold, igual que las demas variables.
- No se calculo el indice C (explicado en el protocolo). Hiperparametros del boosting fijos, sin ajuste.

Desarrollado por Arturo Rodriguez.
