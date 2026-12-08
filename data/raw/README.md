# Datos crudos (`data/raw/`)

El archivo fuente utilizado para construir el corpus es **`dev-v2.0.json`** de **SQuAD 2.0** (Stanford Question Answering Dataset).

- **Sitio oficial:** <https://rajpurkar.github.io/SQuAD-explorer/>
- **Descarga directa:** <https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json>
- **Licencia:** CC BY-SA 4.0 (verificada en el sitio oficial).
- **Fecha de acceso:** 2026-12-06.

## Reproducción
1. Descargar `dev-v2.0.json` y guardarlo en `data/dev-v2.0.json` (no se recomienda versionar el archivo crudo completo en el repositorio).
2. Ejecutar desde la raíz del proyecto:
   ```powershell
   python src/build_corpus.py
   ```
   Esto genera `data/corpus.jsonl`, `data/questions_dev.json` y `data/questions_test.json` con semilla `SEED = 42`.
