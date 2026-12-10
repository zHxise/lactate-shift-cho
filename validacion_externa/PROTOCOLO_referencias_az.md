# Referencias que un revisor pediria, en AZ: protocolo (10 dic 2026)

Escrito antes de calcular cualquiera de estas comparaciones. Segunda excepcion al congelamiento
(autorizada por Arturo el 10 dic 2026): solo AZ, sin cambiar definiciones ni el modelo base.
El objetivo es saber, y reportar sea cual sea el resultado, si el modelo de riesgo diario sin lactato
(M3) aporta algo frente a lo que haria un operador o un modelo flexible.

## Que se compara (mismas filas cultivo-dia, adelanto de 1 dia, mismo QC de gases)

Filas: `est.persona_periodo(raw_l, et, adelanto=1)` de los scripts 12/15/22 (557 filas, 104 cultivos, 100 eventos).

| id | modelo | variables | ajuste |
|---|---|---|---|
| R0 | solo dia | indicadores de dia | logistica, escalado robusto, C = 1.0 |
| R1 | M3 (el modelo del articulo, sin lactato) | `M3` del script 22 | igual |
| R2 | operador, regla sin parametros | puntaje = −dlac_rel (mientras menos sube el lactato hoy, mas riesgo) | sin ajuste |
| R3 | operador, modelo | dia + lac_rel + dlac_rel | igual que R0 |
| R4 | M3 + lactato | `M3` + lac_rel + dlac_rel | igual |
| R5 | caja negra | `M3` + dia numerico | `HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=1.0, random_state=0)`, sin ajuste de hiperparametros |

- lac_rel = L(t) / max L(1..t); dlac_rel = (L(t) − L(t−1)) / max L(1..t); con lactato llevado hacia adelante,
  solo datos hasta el dia t. El lactato min-max de AZ tiene minimo 0, asi que los cocientes son invariantes.
- R2 reemplaza a la "persistencia" de series de tiempo (Kubra 2027), que para un evento de un solo dia
  no tiene un analogo directo; R2 es la regla ingenua mas cercana.
- No hay afinacion de hiperparametros en ningun modelo (evita validacion anidada y ahorra grados de libertad).

## Validacion

- Agrupada por cultivo, 5 particiones x 5 repeticiones promediadas (`c15.predicciones_fuera_de_fold`; en R5
  el mismo esquema con el clasificador de arriba).
- Dejando fuera cada grupo de volumen con >= 15 cultivos; AUC agregado sobre esos grupos.
- IC 95% de AUC y de diferencias por percentiles de 1 000 remuestreos de cultivos completos (semilla 0).

## Metricas

AUC, Brier, pendiente e intercepto de calibracion (regresion logistica de y sobre logit(p) fuera de fold),
tabla de calibracion por deciles, y por modelo con umbrales 0.3 y 0.5: de los cultivos con evento, cuantos
disparan la primera alarma el dia exacto, 1 dia antes, 2 o mas dias antes, o no alarman a tiempo; y de los
cultivos censurados, cuantos disparan alguna alarma (falsa alarma por cultivo). No se calcula el indice C:
para un riesgo discreto por dia con una sola fila de evento por cultivo no hay definicion estandar sin
filas posteriores al evento, y se prefiere no inventar una.

## Contrastes pre-especificados y como se leen (sin criterio de exito)

1. R3 (operador con lactato) vs R1 (M3): si el limite inferior de AUC(R3) − AUC(R1) es > 0, se reporta que el
   operador con lactato supera a M3 y el valor del modelo sin lactato queda en el adelanto de 1 a 2 dias.
2. R5 (caja negra) vs R1: si el limite inferior de AUC(R5) − AUC(R1) es > 0.02, se reporta que la
   interpretabilidad cuesta desempeno; si no, que no se pierde.
3. R1 vs R0: ya conocido; se reporta con el mismo remuestreo.
4. R4 vs R1: cuanto agrega el lactato medido encima de M3.
Los resultados se publican con cualquier signo.

## Lo que no se hara

Cambiar variables, hiperparametros, umbrales o contrastes despues de ver resultados; quitar cultivos;
presentar como confirmatorio algo que no este aqui. Cualquier analisis extra se marca como exploratorio.

Desarrollado por Arturo Rodriguez.
