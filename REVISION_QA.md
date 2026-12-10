# Revisión QA del avance

Las 120 respuestas originales **no se modificaron**. Cambió la forma de medirlas.

## Errores que cambiaban los resultados

| # | Problema | Corrección | Efecto |
|---|---|---|---|
| 1 | El respaldo solo revisaba que la cita existiera, no que probara la respuesta | Nueva métrica: cita literal y pertinente | Qwen baja de 100 % a 68,8 % y empata con Gemma |
| 2 | La latencia mezclaba lecturas con y sin caché de Ollama, y la matriz ignoraba la lectura del prompt | Inferencia sin caché (primera vez que se ve cada documento) | Qwen: de 4,29 s a 8,33 s |
| 3 | La cita `CO2` no calzaba con `CO\n2` del corpus | Se compara sin espacios | Gemma: cita literal de 90 % a 100 % |
| 4 | La matriz contaba dos veces la abstención, daba 4,0 fijo a toda licencia y usaba un tope arbitrario | Fórmula uniforme y análisis de sensibilidad | Qwen: de 3,94 a 3,31. Sigue primero |
| 5 | "Conocimiento previo" era un `False` escrito a mano | Se calcula buscando palabras ajenas al contexto | Se confirma que no hay indicios |
| 6 | Llama DEV12 estaba como "span largo", pero no responde lo preguntado | Pasa a error de extracción | Llama: 11 de 20 aciertos |

## Errores de código

| # | Problema | Corrección |
|---|---|---|
| 7 | Una llamada fallida quedaba como hecha y después rompía `evaluate.py` | Se reintenta; `evaluate.py` avisa |
| 8 | Al repetir el experimento, las etiquetas manuales viejas se aplicaban a respuestas nuevas | Cada etiqueta queda atada a su respuesta |
| 9 | `build_corpus.py` borraba las justificaciones escritas a mano | Se conservan |
| 10 | Oraciones de evidencia cortadas en "i.e.", "et al." e "Y. pestis" (DEV14, TEST04, 14 y 15) y errada en TEST01 | Corregidas; preguntas y respuestas sin cambios |
| 11 | `localhost`: unos 2 s extra por llamada (probable IPv6 en Windows) | `127.0.0.1` |
| 12 | Prompt y parámetros duplicados en código y configuración | Se leen de `config/` y se verifica el hash |
| 13 | Los scripts fallaban si no se ejecutaban desde la raíz | Funcionan desde cualquier carpeta |
| 14 | El HTML dependía de un paquete ausente en `requirements.txt` y salía sin formato | Se elimina: el informe es LaTeX/PDF |

## Pendiente
- **RAM medida:** la pauta pide recursos medidos y solo hay tamaño en disco. El informe trae una estimación rotulada. Con Ollama abierto: `python src/measure_resources.py` la reemplaza por la medición y regenera todo. Conviene hacerlo en el equipo del experimento (Ryzen 5 4500U).
- **TEST10** tiene una referencia errónea en SQuAD. Considerarlo en la entrega final.
