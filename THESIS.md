# EXAFORGE — Tesis Técnica: Runtime INT4 Verificado (Zero-Repack) y Verificador Hermético Anti-Cheat

> **Tesis en una línea (War-Room 2026-12-02 + OK CEO Decisión #1):** En inferencia de LLMs open-weight, la ventaja técnica defendible no viene de slides ni promesas de plataformas de descubrimiento; viene de **kernels CUDA PTX/Triton sin repacking offline verificados bajo un harness hermético anti-cheat que soporta escrutinio hostil en 10 minutos.**

---

## 1. El Cuello de Botella Real en Inferencia GPU

Los equipos que sirven modelos open-weight (`Qwen`, `Llama`, `DeepSeek`, `Mistral`) enfrentan tres problemas medibles en cuantización INT4:

1. **Penalizaciones ocultas de empaquetado y padding:** Librerías estándar como `torchao 0.18` requieren repacking offline a formatos 4D (`tile_packed_to_4d`) y aplican `find_multiple(K, 1024)` — que en `Qwen2.5-1.5B` agrega **`+24.4%` bytes INT4** y eleva la VRAM solo pesos (`memory_allocated`) a `1,340.0 MB` frente a `1,171.7 MB` en EXAFORGE (`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`, `lm_head` excluido simétricamente, `git_dirty: true` pre-commit anclado a `14183b7`).
2. **Fragilidad cross-silicon de extensiones estáticas:** Las extensiones C++ precompiladas (`mslk` / `cutlass_90a`) fallan en arquitecturas nuevas como Blackwell `sm_120`, y los kernels ajustados para una sola GPU pierden rendimiento al cambiar de conteo de SMs (ej. nuestro kernel `g025_i3` de 26 SMs cayó a `0.566×` vs `aten::tinygemm` al correr sin cambios en `A100-80GB` de 108 SMs en `data/a100/production_int4_nvidia_a100_sxm4_80gb.json`).
3. **Benchmarks poco rigurosos:** Sin oráculo numérico exacto FP32 (TF32 OFF), vaciado físico de caché L2 (`64 MB`), pruebas OOD y exclusión simétrica de `lm_head`, las comparaciones de kernels y runtimes producen números que colapsan en due diligence técnica.

---

## 2. Los Dos Pilares Defendibles Hoy (Sin Humo)

1. **Runtime INT4 Zero-Repack (`exaforge/runtime/`):**
   - API de una línea (`exaforge.accelerate_hf(model)`) sobre pesos estándar row-major `(N, K/2)` compilando CUDA C++/PTX vía NVRTC + CUDA Driver API (cero dependencia de `nvcc`), con `g029_i3` (**kernel escrito por expertos y verificado por EXAFORGE**, `parent_id=null` en `data/ledger.jsonl:113`, sin linaje autónomo), Triton RMSNorm, prefill Triton INT4→FP16 y captura `StaticCache` CUDA Graph.
   - Verificado localmente en `RTX 5060` (`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`, 512t, 10 trials, `lm_head` excluido en ambos): **`114.27 tok/s`** (`FP16`) vs `torchao 0.18 + CG` (`BF16`, **sin `torch.compile`**) **`95.18 tok/s`** = **`1.201×`** (donde `~1.15×` proviene de evitar el padding `find_multiple(K, 1024)` de `torchao` y `~1.05×` es ventaja propia de kernel+fusiones), con TTFT a 512t de **`101.87 ms`** (`+7.0%` paridad vs FP16 `95.17 ms`, no prefill acelerado; `3.16×` más rápido que `torchao` tinygemm `321.88 ms`).
2. **Verificador Hermético Anti-Cheat (`exaforge/domains/gpu_kernels/verifier.py` + `scripts/k1_k3_cloud_suite.sh`):**
   - Subproceso aislado por candidato, oráculo FP32 exacto (TF32 OFF), baselines justos TF32 ON (`max-autotune-best` desde commit `14183b7`), flush físico de `64 MB` de L2, 18 pruebas OOD por operador, procedencia criptográfica `source_tree_sha256` y auditoría automática `python3 -I scripts/audit_docs_vs_json.py`.
3. **Prototipo de Búsqueda Evolutiva (Opción de Largo Plazo, NO Moat Actual):**
   - `exaforge/core/optimizer.py` implementa búsqueda multi-isla MAP-Elites conectada al verificador hermético. En el prototipo ciego inicial sobre `ScalingIntelligence/KernelBench` en una RTX 5060 de `8 GB` (`data/autonomous_runs/blind_kb_12x3_gemini3_rtx5060/summary.json`) alcanzó `8/9` ejecutables PASS (`88.9%`) pero solo **`0.8511×`** geomean vs `torch.compile` (`1/9` victorias, `11.42%` RF medio). Por ello, la automatización evolutiva se trata como línea de I+D condicionada a validación datacenter, nunca como afirmación de producto actual.

---

## 3. Principios Innegociables de Ejecución

1. **Cero humo y procedencia exacta:** Las cifras con unidades reconocidas en los documentos auditados del repositorio pasan por `python3 -I scripts/audit_docs_vs_json.py` (±0.5 ULP acotado contra JSONs en `data/`, `data/a100/` y `data/a100_k1_k3/`). Toda proyección comercial va etiquetada `[HIPÓTESIS]`.
2. **Kill Criteria verificados en datacenter A100 (`data/a100_k1_k3/`, commit `b280269`, `git_dirty: true` Colab `.venv`, `0` violaciones):** **K2 PASS** (`1.0487×` `[1.0481, 1.0488]` vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")`, pico `1,207.8 GB/s` / `89.64%` RF), **K3 PASS** (`119.03 tok/s` simétrico `Qwen2.5-7B-Instruct` vs `torchao` `99.06 tok/s` sin `torch.compile` en `BF16`, TTFT 512t `56.83 ms` vs `415.50 ms` = `7.31×` más rápido, VRAM `5,463.1 MB` vs `5,787.9 MB`), **15/15 `max-autotune-best`** (`1.9979×`), y **K1 KILL honesto** (`0.9034×` `[0.9031, 0.9035]` vs `vLLM 0.34.0` `marlin_gemm`, `1/7` shapes ganado a `1.081×`). H100/B200/FP4 siguen siendo objetivos de roadmap (cero corridas en disco).
3. **Disciplina de expansión (`[HIPÓTESIS]`):** Consolidar primero el runtime INT4 zero-repack y verificador hermético en NVIDIA Ampere/Blackwell/Hopper (con FP4/NVFP4 y AMD ROCm en roadmap) antes de evaluar cualquier extensión a otros dominios.
