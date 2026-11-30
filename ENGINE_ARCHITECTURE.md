# EXAFORGE — Arquitectura Técnica del Motor Recursivo (v0.1 → v1.0)

## 1. Filosofía de Diseño

EXAFORGE separa estrictamente el **Núcleo de Descubrimiento Recursivo (agnóstico al dominio)** de los **Entornos de Verificación Física/Matemática (plugins de dominio)**.

```text

├── THESIS.md                     # Tesis civilizatoria y flywheel económico
├── ENGINE_ARCHITECTURE.md        # Este documento
├── FUNDING_PLAYBOOK.md           # Plan de 45 días para Mega-Funding
├── pyproject.toml                # Empaquetado limpio
├── data/                         # Estado persistente (gitignoreado salvo benchmarks clave)
│   ├── hardware_profile.json     # Roofline empírico medido en esta GPU
│   ├── ledger.jsonl              # Registro inmutable append-only de cada experimento
│   ├── primitives.json           # Grafo de primitivas descubiertas reutilizables
│   └── islands/                  # Población MAP-Elites por tarea
└── exaforge/
    ├── cli.py                    # Interfaz de comando para humanos y agentes
    ├── core/                     # 100% AGNÓSTICO AL DOMINIO
    │   ├── types.py              # Contratos tipados (Candidate, EvalResult, Niche, etc.)
    │   ├── ledger.py             # Persistencia JSONL + grafo de primitivas
    │   ├── archive.py            # Archivo evolutivo MAP-Elites Multi-Isla + detector de estancamiento
    │   ├── evaluator.py          # Protocolo DomainEvaluator
    │   └── evolution.py          # Orquestador del ciclo evolutivo y prompts meta-recursivos
    └── domains/
        └── gpu_kernels/          # DOMINIO #1: Síntesis Autónoma de Kernels GPU (Triton/CUDA)
            ├── hardware.py       # Medición empírica del Roofline (BW GB/s + TFLOPs reales)
            ├── benchmarks.py     # Suite de operadores críticos de inferencia LLM/MoE
            ├── verifier.py       # Verificador hermético anti-trampa en subproceso aislado
            └── seeds/            # Kernels semilla (baselines Triton iniciales para evolucionar)
```

---

## 2. Cómo Funciona el Ciclo Recursivo de Descubrimiento

```text
            ┌─────────────────────────────────────────────┐
            │        Meta-Strategist (Capa Recursiva)     │
            │  Audita ledger → detecta estancamiento →    │
            │  reescribe operadores de mutación/cruce     │
            └──────────────────────┬──────────────────────┘
                                   │ actualiza estrategias
                                   ▼
┌───────────────────┐     ┌────────────────────┐     ┌────────────────────────────┐
│  MAP-Elites Pool  │────▶│  Generador Multi-  │────▶│  Verificador Hermético     │
│  (Múltiples Islas │     │  Modelo / Mutador  │     │  (Subproceso Aislado)      │
│   + Diversidad)   │◀────│  (usa diagnóstico  │◀────│  • Correctitud multi-dist  │
└─────────┬─────────┘     │   físico + grafo)  │     │  • Shapes dinámicos/OOD    │
          │               └────────────────────┘     │  • L2 flush + CUDA Events  │
          ▼                                          │  • Roofline % + Diagnóstico│
┌───────────────────┐                                └────────────────────────────┘
│  Ledger + Grafo   │
│  de Primitivas    │  Extrae patrones ganadores reutilizables entre problemas
└───────────────────┘
```

### Componentes Clave

#### A. Archivo MAP-Elites Multi-Isla (`exaforge/core/archive.py`)
- En vez de guardar solo "el mejor archivo actual" (que atrapa la búsqueda en un mínimo local), mantiene una **rejilla de nichos** indexada por descriptores de comportamiento (en GPU kernels: `regime_bucket` × `code_complexity_bucket` × `memory_footprint_bucket`) repartida en múltiples **islas** independientes con migración periódica.
- Calcula una métrica explícita de **entropía / estancamiento** por isla: si tras $K$ generaciones no hay mejora $> 1\%$, dispara una señal de **Meta-Intervención** para forzar cambios estructurales de arquitectura (no ajustes cosméticos de `BLOCK_SIZE`).

#### B. Perfilador Empírico de Roofline (`exaforge/domains/gpu_kernels/hardware.py`)
- No depende de hojas de datos teóricas engañosas. Mide directamente en la GPU real:
  1. **Ancho de banda sostenible real (GB/s)** vía copia vectorial masiva (`STREAM copy` con vaciado de caché).
  2. **Cómputo pico sostenible real (TFLOPs FP16/BF16/TF32)** vía GEMM grande en Tensor Cores.
  3. **Punto de inflexión (Ridge Point en FLOPs/Byte)** para clasificar cada problema con precisión física: *Memory-Bound* vs *Compute-Bound*.

#### C. Verificador Hermético Anti-Trampa (`exaforge/domains/gpu_kernels/verifier.py`)
Diseñado para cumplir y superar los estándares de **KernelBench-Verified**:
1. **Aislamiento de proceso:** Cada candidato compila y corre en un proceso hijo (`subprocess`) con timeout estricto. Un `CUDA illegal memory access` o OOM nunca corrompe ni detiene el motor.
2. **Validación numérica multi-distribución:** Comprueba salidas contra referencia `float64/float32` en:
   - Distribución normal estándar $\mathcal{N}(0, 1)$
   - Distribución uniforme con desplazamiento negativo/positivo
   - Valores de alta magnitud / cercanos a cero (estabilidad de `exp`, `rsqrt`, `softmax`)
3. **Validación de shapes dinámicos (anti-hardcoding):** Además de los shapes de benchmark, evalúa **shapes no alineados / primos / no potencia de 2** (ej. `B=3, S=137, D=3072` o `N=773`) que destruyen cualquier kernel que asuma múltiplos de 128 o cachee salidas.
4. **Benchmarking riguroso:**
   - Warmup explícito antes de cronometrar.
   - **L2 Cache Flush** (escritura en buffer de 64 MB en GPU) antes de cada medición de CUDA Events para evitar lecturas artificialmente rápidas desde L2.
   - Comparación simultánea contra **PyTorch Eager (TF32 ON)** y **`torch.compile(mode="max-autotune")`** (cuando el backend esté disponible).
   - Reporte de **mediana, p10, p90, ancho de banda efectivo (GB/s), % del Roofline empírico** y diagnóstico físico automático para alimentar la siguiente mutación.

---

## 3. Suite Inicial de Fronteras (Dominio #1 — Inferencia LLM/MoE)

Seleccionamos 3 operadores críticos en producción donde el costo de memoria y la fragmentación de kernels penalizan fuertemente a PyTorch y `torch.compile`:

| ID | Operador | Por qué vale millones en producción | Cuello de botella físico |
|---|---|---|---|
| `fused_rmsnorm_swiglu` | RMSNorm + Dual Gate/Up + SiLU + Mul (o RMSNorm + Residual + Gate-Act) | Ejecutado en cada bloque de Llama, Qwen, DeepSeek y Gemma. PyTorch escribe/lee tensores intermedios a HBM/GDDR7 múltiples veces. | **Memory-Bandwidth Bound** (eliminación de tráfico DRAM) |
| `fused_moe_router_topk` | Logits → Softmax estable → Top-K → Renormalización de pesos (DeepSeek/Mixtral/Qwen-MoE) | Reducciones sobre $E \in \{8, 64, 128, 256\}$ expertos con alta latencia de lanzamiento y múltiples pasadas en PyTorch. | **Latency & Reduction Bound** (fusión en un solo kernel warp-level) |
| `fused_int4_dequant_gemv` | Descuantización INT4 empaquetado por grupos (escala FP16 + zero-point) fusionada con GEMV (decode $M=1..4$) | Determina directamente los tokens/segundo de inferencia LLM. Si descuantizas a DRAM primero, pierdes 4x de ancho de banda. | **Strict Memory-Bandwidth Bound** (objetivo: acercarse al 80–90% del BW real) |

---

## 4. Ruta de Escalado a Dominios Futuros (Sin Reescribir el Núcleo)

Cuando Dominio #1 genere tracción, récords públicos y capital:
- `exaforge/domains/cuda_ptx/` — Evolución directa de CUDA C++ / PTX inline / CuTe DSL para Blackwell `sm_120` y `sm_100` (NVFP4, TMA async copies, warp specialization).
- `exaforge/domains/eda_circuits/` — Optimización evolutiva de circuitos lógicos y compilación cuántica/ASIC.
- `exaforge/domains/molecular_sim/` — Descubrimiento de materiales y catalizadores acoplado a simuladores cuánticos/moleculares y APIs de laboratorios robóticos.
