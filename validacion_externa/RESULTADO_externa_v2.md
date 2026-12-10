# Resultado de la validacion externa v2 (10 dic 2026)

Reglas: `PROTOCOLO_externa_v2.md` (commits 46848f7 y 49d6973, con la enmienda 1).
Modelo congelado: `modelo_transferible.joblib`, SHA-256 `20fd08bc...2754` (commit d567514).
Script de evaluacion fijado antes de correr Ramm: commit 5602982. Se corrio una sola vez; los
resultados estan en el commit 1c014b5. Ningun parametro, variable ni criterio cambio despues de ver cifras.

## Veredicto del analisis principal: FRACASO (segun el criterio escrito de antemano)

Pregunta: ¿agregar la VCD relativa mejora el AUC sobre usar solo el dia, en cultivos de otro laboratorio?

| | solo dia | dia + VCD relativa | mejora (IC 95%, bootstrap por experimento) |
|---|---|---|---|
| AUC en Ramm | 0.694 | 0.678 | **-0.016 (-0.075 a +0.028)** |
| Brier en Ramm | 0.104 | 0.125 | peor con la VCD |
| AUC en AZ (validacion por cultivo) | 0.815 | 0.834 | +0.019 (+0.006 a +0.032) |

- Criterio: exito si el limite inferior del IC es mayor que 0. Salio -0.075: fracaso.
- Datos: 21 cultivos elegibles de 11 experimentos, 117 cultivo-dias, 11 eventos en 6 experimentos
  (cumple el minimo de "concluyente": 6 experimentos y 10 eventos, justo en el borde).
- Los 11 eventos son todos **batch**. Los 5 cultivos fed-batch elegibles (EXP010, EXP011 R01, EXP012)
  no tuvieron shift dentro de la ventana (lactato maximo de 7 a 9 g/L): el regimen mas parecido a AZ
  no aporta ningun evento. Desglose batch: mejora -0.016 (-0.099 a +0.037).
- Con tan pocos eventos el IC es ancho: no descarta una mejora pequena (+0.03) ni una perdida de -0.07.
  Lo que si dice es que no hay evidencia de que la VCD relativa agregue algo fuera de AZ.

## Descriptivos pre-especificados

- **Dia predicho** (distribucion de riesgo implicada): +-1 dia en 9 de 11 con solo el dia, 7 de 11 con
  dia + VCD, 9 de 11 con la constante de AZ (dia 6). Exacto: 1 de 11 en los tres. No supera a la constante.
- **Detector congelado** (`detect.py`, 0.30) contra la etiqueta del script 11: coinciden en los 21
  cultivos (11 con shift, mismo dia exacto en los 11; 10 sin shift en ambos). Las dos definiciones no se
  distinguen en estos datos, que tienen un lactato mucho mas limpio que AZ.
- **Contraste de diseno de validacion en AZ** (`disenio_validacion_az.csv`), mismo modelo:

| modelo | AUC filas al azar | AUC por cultivo | diferencia (IC 95%) | AUC grupo de volumen fuera | diferencia con cultivo (IC 95%) |
|---|---|---|---|---|---|
| completo (M3) | 0.947 | 0.943 | +0.004 (-0.001 a +0.011) | 0.927 | -0.022 (-0.041 a -0.005) |
| dia + VCD relativa | 0.830 | 0.834 | -0.004 (-0.010 a +0.002) | 0.790 | -0.044 (-0.066 a -0.024) |
| solo dia | 0.815 | 0.815 | 0.000 (-0.011 a +0.009) | 0.774 | -0.038 (-0.074 a -0.007) |

  Con este modelo (sin identificador de cultivo, solo 8 a 20 variables, regresion logistica) separar por
  filas en vez de por cultivo **no** infla el AUC. Lo que si cuesta es dejar fuera un grupo de volumen
  (-0.02 a -0.04). El punto "las filas al azar inflan los resultados" no se puede sostener con este modelo;
  solo aplicaria a modelos que puedan memorizar cultivos (por ejemplo con el codigo del cultivo como variable).

## Desviaciones y hechos a declarar

1. **EXP009 excluido por una consecuencia no prevista de la regla de rejilla.** El protocolo prohibe extrapolar;
   el primer lactato de EXP009 es a las 24.5 h (el de t = 0 es NaN), asi que el dia 1 quedo fuera del rango y
   los dos reactores cayeron en "menos de 6 dias". Se detecto al revisar la tabla de elegibilidad despues de
   ver el resultado primario. El analisis principal NO se cambio. Como exploratorio (`sensibilidad_exp009.py`,
   escrito despues del resultado) se repitio tolerando 1 h al inicio: 23 cultivos, 12 experimentos, 13 eventos en
   7 experimentos; mejora de AUC -0.006 (-0.064 a +0.036), Brier 0.111 contra 0.130. Misma conclusion.
2. **Hash del detector.** El protocolo anterior fijo `detect.py` con SHA-256 19e46eae... (commit eced148);
   el archivo actual tiene otro hash (1ccbd6b3...) por cambios de documentacion posteriores (commit 32befff).
   Comparado sin docstrings, el codigo es identico (arbol sintactico igual), asi que el comportamiento no cambio.
3. **Otros motivos de exclusion** (reglas del protocolo, aplicadas tal cual): EXP011 R02, shift el dia 3
   (la nota del descriptor menciona contaminacion en EXP011); EXP009 (punto 1).
4. **Lo que se vio antes:** ver la seccion del protocolo. NISTCHO sigue sin analizarse (exploratorio y pendiente).
5. **Los 5 cultivos con lactato muy alto sin shift** (fed-batch, 7 a 9 g/L) se tratan como censurados, como en AZ.
6. Limitaciones: pocos eventos (11), un solo regimen con eventos (batch), un laboratorio, una linea celular,
   reactores duplicados no independientes (por eso el bootstrap es por experimento). El modelo reducido solo
   agregaba +0.019 de AUC en AZ, lo que deja poco margen para detectarlo afuera.

## Lectura

Fuera de AZ, la VCD relativa no mejora la prediccion del dia en riesgo respecto a solo el dia, y el modelo de solo
el dia ya baja de 0.82 a 0.69. Esta prueba no valida ni refuta el modelo completo (24 variables, receta de
temperatura): esas variables no existen en Ramm. Debe presentarse como una prueba externa negativa o no
concluyente del componente transferible, no como una validacion.

Desarrollado por Arturo Rodriguez.
