# EXAFORGE — Plan de Guerra de 45 Días hacia Funding Deep-Tech (Edición Post P0-3 A100 · 2026-12-02)

> **Regla #1 del Deep-Tech Funding en 2026:** Sin pedigree de MIT/DeepMind no se gana con slides ni hype; **se gana con un artefacto técnico abierto, hermético y auditable que sobreviva 10 minutos de escrutinio hostil de un socio técnico de Sequoia/a16z/Founders Fund.**  
> **Regla Permanente del CEO (Martin, 2026-12-02):** **NO se creará nueva empresa** (ni S.A.S. Ecuador ni Delaware C-Corp). Operamos con RUC personal `1715063614001`, correo `martin@zerionstudio.com` y producto vivo `https://zerionstudio.com/exaforge`. **NVIDIA Inception queda PAUSADO / OMITIDO**; todo el foco ejecutable pasa a **Google for Startups Cloud Program — Start Tier ($2,000)** y **AWS Activate Founders ($1,000)** (+ aceleradoras pre-incorporación).  
> **Posicionamiento Oficial:** **Runtime INT4 verificado (zero-repack CUDA PTX + Triton) + Verificador Hermético Anti-Cheat**. `g029_i3` es un kernel escrito por expertos y verificado por EXAFORGE (`parent_id=null` en `data/ledger.jsonl:113`, sin linaje autónomo); la búsqueda autónoma ciega en `KernelBench` sigue siendo prototipo de I+D (`0.8511×` vs `torch.compile`, `1/9` victorias, `11.42%` RF medio). Cero corridas H100/H200/B200/GB200/FP4 en disco (strictly roadmap).

---

## 1. Estado de Evidencia Datacenter (Post P0-3 en `NVIDIA A100-SXM4-40GB`)

Cerramos **P0-3** en `NVIDIA A100-SXM4-40GB` (`commit b280269`, `git_dirty: true` por `.venv`/untracked en Colab con `source_tree_sha256` `3278cae8...` verificado bit-a-bit, `0` violaciones de protocolo, $0 gasto extra):

1. **Criterio A — Higiene Cero-Humo (PASS):** `9/9` documentos raíz pasando `python3 -I scripts/audit_docs_vs_json.py` con `0` violaciones.
2. **K2 PASS (`data/a100_k1_k3/marlin_70b_showdown_nvidia_a100_sxm4_40gb.json`):** **`1.0487×`** (`95%` CI `[1.0481, 1.0488]`) vs `torch.compile(torchao, mode="max-autotune-no-cudagraphs")` en `100` replays × `200` muestras intercaladas cold-L2; pico **`1,207.8 GB/s`** (`89.64%` RF); `1.2377×` vs `tinygemm`, `2.0936×` vs `bnb NF4`, `2.8045×` vs `cuBLAS FP16`.
3. **K3 PASS (`data/a100_k1_k3/hf_real_llm_k3_m1_nvidia_a100_sxm4_40gb.json` & `hf_real_llm_k3_m4`):** `Qwen/Qwen2.5-7B-Instruct` simétrico (`lm_head` excluido en ambos, 512t prompt, 10 trials): **`119.03 tok/s`** `[119.00, 119.06]` vs `torchao 0.18 + CG` (`BF16`, **sin `torch.compile`**) **`99.06 tok/s`** (`1.202×`), `1.648×` vs `bnb` (`72.23 tok/s`), `1.955×` vs `FP16` (`60.90 tok/s`). TTFT 512t **`56.83 ms`** vs `torchao` **`415.50 ms`** (**`7.31×`** más rápido, ratio `0.1368×`; FP16 `44.34 ms`); VRAM simétrica **`5,463.1 MB`** vs `torchao` **`5,787.9 MB`** (`-324.8 MB`); `M=4` **`362.53 tok/s`** vs FP16 `212.03 tok/s` (`1.710×`, TTFT `157.89 ms` vs `154.18 ms`).
4. **15-Op `max-autotune-best` PASS (`data/a100_k1_k3/verified_report_max_autotune_nvidia_a100_sxm4_40gb.json`):** **`15/15 PASS`**, **`1.9979×`** geomean vs `max-autotune-best`, **`4.1369×`** vs eager, **`42.82%`** mean RF (`KernelBench 10/10`: `1.7028×` compile / `2.6601×` eager).
5. **K1 KILL Honesto (Real `vLLM 0.34.0` `marlin_gemm`):** **`0.9034×`** (`95%` CI `[0.9031, 0.9035]`, `1/7` shapes ganado a `1.081×` en shape 1 `Qwen2.5-7B QKV`; `1,207.8` vs `1,265.6 GB/s` en 70B FFN M=1). Retiramos todo claim de vencer a Marlin; posicionamos como zero-repack INT4 alcanzando `~90.3%` de Marlin repacked mientras vence a `FP16`/`bnb`/`torchao` en throughput de decode CUDA Graph `M=1` (`119.03` vs `60.90` / `72.23` / `99.06 tok/s`; FP16 prefill TTFT es más rápido `44.34 ms` vs `56.83 ms` y `bnb` VRAM es `5,352.7 MB` vs `5,463.1 MB`).
6. **Validación Local Blackwell (`RTX 5060`, `data/hf_real_llm_k3_symmetric_qwen25_1_5b_rtx5060.json`, `git_dirty: true` anclado a `14183b7`):** `114.27 tok/s` vs `torchao` (`BF16`, **sin `torch.compile`**) `95.18 tok/s` (`1.201×`; `find_multiple(K, 1024)` agrega `+24.4%` bytes INT4 explicando `~1.15×`, dejando `~1.05×` de kernel+fusiones; VRAM solo pesos `memory_allocated` `1,171.7 MB` vs `1,340.0 MB`), TTFT 512t `101.87 ms` (`+7.0%` vs FP16 `95.17 ms`, `3.16×` vs `torchao` `321.88 ms`).

---

## 2. Calendario de Guerra Actualizado (45 Días)

### Semana 1 (1–7 dic): Higiene Cero-Humo + P0-3 A100 + 2 Grants Activos
- [x] **P0-1, P0-1b, P0-2 (2 dic, Aprobado Bar Raiser):** Gate CI `scripts/audit_docs_vs_json.py`, benchmark simétrico RTX 5060, web viva en `https://zerionstudio.com/exaforge`.
- [x] **P0-3 A100-40GB K1–K3 (2 dic):** 6 artefactos auditados en `data/a100_k1_k3/` (`K2 PASS`, `K3 PASS`, `15/15 max-autotune-best`, honesto `K1 KILL`).
- [ ] **Envío de 2 Grants sin Dilución (2–4 dic, OK final de Martin):** Enviar **Google for Startups Cloud Program — Start Tier ($2,000)** y **AWS Activate Founders ($1,000)** usando [`GRANTS_SUBMISSION_PACK.md`](GRANTS_SUBMISSION_PACK.md) + RUC `1715063614001` + `martin@zerionstudio.com` + `https://zerionstudio.com/exaforge` (NVIDIA Inception pausado/omitido por regla CEO).

### Semana 2 (8–14 dic): Cierre de Brecha K1 + Bring-Up H100 (`[HIPÓTESIS]`)
- [ ] Usar créditos GCP/AWS aprobados para optimizar `g029_i3` (cerrar brecha `~9.7%` vs Marlin repacked sin repacking offline) y correr `scripts/k1_k3_cloud_suite.sh` en H100 (`sm_90a`, roadmap target).
- [ ] Ejecutar campaña ciega en `ScalingIntelligence/KernelBench` en GPU datacenter (eliminando los `3/12` OOM de 8 GB) para medir curva de escalamiento real.

### Semanas 3–4 (15–28 dic): Design Partners + Artefacto Público (`[HIPÓTESIS]`)
- [ ] Lista priorizada de 100+ equipos de inferencia GPU (`[HIPÓTESIS]`) y outreach técnico (con OK CEO) ofreciendo piloto de 7 días sobre operadores críticos.
- [ ] Preparar lanzamiento público (GitHub + Technical Report + demo reproducible de 90s), bloqueado hasta OK CEO.

### Semanas 5–6 (29 dic–15 ene): Lanzamiento Público + Aceleradoras / Partners (`[HIPÓTESIS]`)
- [ ] Lanzamiento público en GitHub + X + Show HN (solo con OK CEO).
- [ ] Outreach a socios técnicos Deep-Tech / AI Infra y aceleradoras pre-incorporación liderando con el repo reproducible y `data/a100_k1_k3/`.

---

## 3. Reglas de Gobernanza (No Negociables)

1. **Cero envíos externos sin OK CEO:** Nunca enviar formularios de grants, emails a partners ni hacer `git push` público a `main` / X / HN sin aprobación explícita de Martin.
2. **Gate Automático de CI (`.github/workflows/docs-audit.yml`):** Todo cambio de documentación debe pasar `python3 -I scripts/audit_docs_vs_json.py` (9/9 docs raíz, exit `0`) y `pytest tests/test_audit_docs_vs_json.py`.
3. **Kill Criteria 48h:** Cualquier experimento o claim que no pase su Kill Criterion (como K1 vs Marlin) se reporta honestamente y se retira el claim de inmediato.
