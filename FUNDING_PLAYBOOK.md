# EXAFORGE — Plan de Guerra de 45 Días hacia Funding Deep-Tech (Edición Cero-Humo · 2026-12-02)

> **Regla #1 del Deep-Tech Funding en 2026:** Sin pedigree de MIT/DeepMind no se gana con slides ni hype; **se gana con un artefacto técnico abierto, hermético y auditable que sobreviva 10 minutos de escrutinio hostil de un socio técnico de Sequoia/a16z/Founders Fund.**  
> **Pivote Estratégico (War-Room 2026-12-02 + OK CEO Decisión #1):** Posicionamiento oficial = **Runtime INT4 verificado (zero-repack CUDA PTX + Triton) + Verificador Hermético Anti-Cheat**. Se prohíbe vender narrativa de plataforma de descubrimiento autónoma mientras el prototipo ciego en `KernelBench` marque `0.8511×` vs `torch.compile` (`1/9` victorias, `11.42%` RF medio) y `g029_i3` tenga `parent_id=null` en `data/ledger.jsonl:113` (escrito por expertos y verificado por EXAFORGE).

---

## 1. Qué Exige un Cheque Institucional en Infraestructura GPU

Los fondos de infraestructura profunda (General Catalyst, a16z, Sequoia, Founders Fund, Conviction, Lux Capital, Eclipse) validan 4 puntos en orden estricto:

1. **Criterio A — Higiene Cero-Humo (Gate Obligatorio):** `6/6` documentos flagship pasando `python3 -I scripts/audit_docs_vs_json.py` con 0 violaciones, cero cifras inventadas y divulgación explícita de cada limitación metodológica.
2. **Criterios B, C y D / K1–K3 — Evidencia Datacenter Irrefutable (`scripts/k1_k3_cloud_suite.sh`):**
   - **B (Local PASS en RTX 5060, pendiente 7B A100/H100):** Decode simétrico (`lm_head` excluido en ambos lados) `> 1.05×` vs `torchao` sin solapamiento de IC `95%` (verificado localmente en `data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`: `114.27 tok/s` vs `95.18 tok/s` = `1.201×` en `Qwen2.5-1.5B` RTX 5060, `git_dirty: true` pre-commit anclado a `14183b7`; `torchao 0.18` `BF16` sin `torch.compile` rellena `find_multiple(K, 1024)` con `+24.4%` bytes INT4 explicando `~1.15×` y dejando `~1.05×` de kernel+fusiones; VRAM solo pesos `memory_allocated` `1,171.7 MB` vs `1,340.0 MB`).
   - **C / K3 (Local PASS en RTX 5060, pendiente 7B A100/H100):** Prefill TTFT a 512 tokens `<= 1.50×` `torchao` (local RTX 5060: `101.87 ms` = `+7.0%` paridad vs FP16 `95.17 ms` y `3.16×` más rápido que `torchao` tinygemm `321.88 ms`).
   - **D / K1 (Pendiente Cloud A100/H100):** Head-to-head real contra `vllm._custom_ops.gptq_marlin_gemm` (en `data/a100/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json` fue `available: false` por falta de `requests`, y en `70B M=1` perdimos vs `torchao_int4_compile` `0.947×` Attn / `0.932×` FFN).
   - **K2 (Pendiente Cloud A100/H100):** 100 replays × 200 rondas intercaladas aleatorias con cold-L2 físico real e IC `95%` emparejado contra `torch.compile(torchao)` y `max-autotune-best` (los reportes históricos `data/verified_report_v1.json` y `data/a100/verified_report_nvidia_a100_sxm4_80gb.json` usaron `mode="default"`, ya parcheado en commit `14183b7`).
3. **Grants sin Dilución (`0%` equity) antes del 7 dic:** Asegurar créditos GPU en **NVIDIA Inception**, **Google for Startups Cloud Program (Start Tier $2,000 → Scale AI tras ronda)** y **AWS Activate Founders ($1,000–$5,000)** siguiendo [`GRANTS_SUBMISSION_PACK.md`](GRANTS_SUBMISSION_PACK.md) una vez confirmada entidad legal + web viva + correo corporativo.
4. **Tracción Comercial Real (`[HIPÓTESIS]`):** Pilotos técnicos / LOIs con equipos de inferencia open-weight (`>$50K/mes` en GPUs `[HIPÓTESIS]`) después de cerrar K1–K3 datacenter (Bar Raiser estima que 30 contactos fríos esperan ~0.8 LOIs `[HIPÓTESIS]`, por lo que cerrar 3 LOIs requerirá ~100–120 contactos calificados `[HIPÓTESIS]`).

---

## 2. Calendario de Guerra Actualizado (45 Días)

### Semana 1 (1–7 dic): Higiene Cero-Humo + Grants + Validación Local B/C
- [x] **P0-2 (2 dic, Aprobado Bar Raiser):** Suite `pytest` (`16/16 PASS`) + benchmark simétrico `lm_head` + 512t en RTX 5060 (`data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`), pasando Criterios B y C localmente ($0 cloud).
- [x] **P0-1 (2 dic, Aprobado Bar Raiser):** Endurecer `scripts/audit_docs_vs_json.py` (asimetría `lm_head`, ruido PPL ~150t, bloqueo `g029_i3` autónomo, salvedades P0-2) + purgar `6/6` docs flagship (`943cd9a`, con `source_tree_sha256` de P0-2 anclado a `14183b7`) + push `t3/exaforge-funding-warroom` (autorizado por CEO).
- [ ] **Checklist CEO (2–4 dic):** Confirmar entidad legal + web viva + correo `martin@<domain>` + Billing ID GCP + cuenta AWS Paid -> enviar 3 Grants sin dilución (con OK final de Martin).

### Semana 2 (8–14 dic): Validación Datacenter A100/H100 (K1–K3 + `max-autotune-best`)
- [ ] Ejecutar `bash scripts/k1_k3_cloud_suite.sh` en A100/H100 (presupuesto acotado aprobado por CEO):
  - **K1:** Head-to-head real contra `vLLM Marlin` en shapes 7B, Llama-3-8B (`N=14336`) y 70B (`M=1` y `M=4`).
  - **K2:** 100 replays × 200 rondas intercaladas cold-L2 + IC `95%` emparejado.
  - **K3:** `Qwen/Qwen2.5-7B-Instruct` simétrico (`lm_head` excluido en ambos) con prompt 512 tokens × 10 trials + fused Triton prefill.
  - **15-Op Audit:** Re-correr `scripts/reproduce_all.py` con `max-autotune-best` y provenance `source_tree_sha256` limpio.
- [ ] Si K1–K3 sobreviven en datacenter, ejecutar campaña ciega en `ScalingIntelligence/KernelBench` en GPU datacenter (eliminando los `3/12` OOM de 8 GB) para medir curva de escalamiento real.

### Semanas 3–4 (15–28 dic): Design Partners + Artefacto Público
- [ ] Construir lista priorizada de 100+ equipos de inferencia GPU (`[HIPÓTESIS]`) y lanzar outreach técnico (con OK CEO) ofreciendo auditoría/piloto de 7 días sobre sus 3 operadores críticos.
- [ ] Preparar kit de lanzamiento (GitHub público + Technical Report actualizado con K1–K3 datacenter + demo reproducible de 90s), bloqueado hasta OK CEO.

### Semanas 5–6 (29 dic–15 ene): Lanzamiento Público + Fundraising Institucional
- [ ] Lanzamiento público en GitHub + X + Show HN (solo con K1–K3 PASS + OK CEO).
- [ ] Outreach a 25 socios técnicos de fondos Deep-Tech / AI Infra (General Catalyst, a16z, Sequoia, Founders Fund, Conviction, Lux, YC) liderando con el repo reproducible y el reporte K1–K3.

---

## 3. Reglas de Gobernanza (No Negociables)

1. **Cero envíos externos sin OK CEO:** Nunca enviar formularios de grants, emails a VCs/partners ni hacer `git push` público a `main` / X / HN sin aprobación explícita de Martin.
2. **Gate Automático de CI (`.github/workflows/docs-audit.yml`):** Todo cambio de documentación debe pasar `python3 -I scripts/audit_docs_vs_json.py` (9/9 docs raíz, exit `0`) y `pytest` (`86/86` en CI; `102/102` en suite local GPU).
3. **Kill Criteria 48h:** Cualquier experimento o claim que no pase su Kill Criterion verificado con FP32 oracle + 64 MB L2 flush se retira inmediatamente y se documenta como aprendizaje.
