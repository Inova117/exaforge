# EXAFORGE — Plan de Guerra de 45 Días hacia Mega-Funding ($5M–$50M+ Seed)

> **Regla #1 del Deep-Tech Funding en 2026:** Un founder sin pedigree de MIT/DeepMind no compite con slides; **gana haciendo que un benchmark abierto, reproducible e innegable obligue a los socios técnicos a responder en 10 minutos.**

---

## 1. Qué Exige un Cheque Grande ($5M–$50M Seed) en esta Categoría

Los fondos que lideran rondas en esta frontera (General Catalyst — *Standard Kernel $20M*, a16z / Accel / NVIDIA — *Periodic Labs $300M*, Sequoia, Founders Fund, Thrive, Lux Capital, Eclipse, Conviction) evalúan 4 cosas en orden exacto:

1. **La Prueba Imposible (El Artefacto):** Un motor real corriendo en vivo que descubre automáticamente kernels que vencen a PyTorch Eager **y** `torch.compile(mode="max-autotune")` en **1.5× a 5×+** sobre cargas reales de LLMs/MoE, acercándose al **70–90% del Roofline físico**, bajo verificación auditada sin trampa.
2. **Automatización vs. Artesanía Manual:** Demostrar con el `ledger.jsonl` y el árbol genealógico evolutivo que los descubrimientos los encontró **el motor de forma autónoma** (y que el motor mejora con más presupuesto de cómputo: *scaling law de descubrimiento*).
3. **Transferibilidad / Visión de $100B+:** Probar que el mismo núcleo agnóstico se porta a **múltiples operadores, múltiples GPUs (RTX 5060 Blackwell local → H100/B200 en cloud → AMD ROCm)** y que la arquitectura se extiende naturalmente a EDA/silicio y simulación científica.
4. **Hambre Comercial (Design Partners):** Al menos 2–3 cartas de intención o pruebas piloto con empresas que gastan >$50k–$500k/mes en inferencia GPU dispuestas a pagar por reducir su factura 20–40%.

---

## 2. Calendario de Guerra (45 Días)

### Semanas 1–2 (Días 1–14): Motor v0.1 + Primeros Récords Reproducibles en Blackwell
- [x] Definir tesis, arquitectura agnóstica y verificador hermético anti-trampa.
- [ ] Medir Roofline empírico real en nuestra **RTX 5060 Blackwell (`sm_120`)** y establecer baselines auditados (`eager` + `torch.compile`) para los 3 operadores LLM/MoE.
- [ ] Ejecutar los primeros **100+ ciclos evolutivos autónomos** con EXAFORGE hasta superar limpiamente a `torch.compile` en los 3 operadores (objetivo: **>75% del Roofline empírico** en los operadores memory-bound).
- [ ] Graficar la **Curva de Escalamiento de Descubrimiento** (calidad del kernel vs. generaciones evolutivas y costo de cómputo).

### Semanas 3–4 (Días 15–28): Validación en Cloud (H100 / B200) + Estándar Público
- [ ] Usar créditos de Google Cloud / GPU cloud para correr el **mismo motor EXAFORGE** sobre **H100 / B200** y sobre un subconjunto auditado de **KernelBench-Verified (Level 2 & 3)** — demostrando que el motor no está atado a una sola GPU ni a un solo operador.
- [ ] Construir el **Dashboard Interactivo de Genealogía Evolutiva** (visualización en vivo de cómo las islas MAP-Elites mutan código, leen el Roofline, descartan fallos y descubren fusiones superiores).
- [ ] Aplicar a **NVIDIA Inception** (gratuito, sin equity → créditos cloud, acceso técnico a Blackwell/CUDA y canal directo a VCs de infraestructura).
- [ ] Aplicar a **Google Cloud for Startups (AI Tier)** y **AWS Activate** para asegurar $100k–$350k en créditos de cómputo GPU sin dilución.

### Semanas 5–6 (Días 29–45): Lanzamiento Público Viral + Ronda de Mega-Funding
- [ ] **Publicación Bomba (GitHub + Technical Report + Demo en X/HN):**
  - Liberar el verificador hermético + resultados reproducibles + video de 90 segundos mostrando al motor rompiendo el baseline de `torch.compile` en vivo en Blackwell y H100.
  - Título de alto impacto basado en datos verificados (cero humo, 100% reproducible con un comando).
- [ ] **Outreach a 15–20 empresas de inferencia IA** (startups de voz/video/LLM/coding que queman GPU) ofreciendo un piloto gratuito de 7 días: *"danos tus 3 cuellos de botella en PyTorch; nuestro motor los optimiza en 48h y solo cobramos % del ahorro verificado."*
- [ ] **Aplicaciones y Outreach Directo a Capital Tier-1:**
  - **Programas de alta señal:** Y Combinator (track Deep-Tech / AI Infra), Sequoia Arc, a16z Infra / Speedrun, Conviction Embed, South Park Commons.
  - **Fondos Deep-Tech / Infraestructura:** Founders Fund, General Catalyst, Thrive Capital, Lux Capital, Eclipse Ventures, Radical Ventures, Felicis, Benchmark.
  - **Ángeles Estratégicos de Silicio/IA:** Nat Friedman, Daniel Gross, Elad Gil, Jeff Dean / investigadores de compiladores y sistemas, fundadores de infra de IA.

---

## 3. Estructura del Paquete de Levantamiento (Solo 3 Piezas)

1. **El Repo + Benchmark Reproducible (60 segundos para verificar):** Un comando que reproduce el speedup y la curva evolutiva.
2. **El Memo de 2 Páginas (Estilo Sequoia / Founders Fund):**
   - El muro de 21–23.5% de roofline de los LLMs actuales.
   - Por qué nuestro motor recursivo + física de hardware lo rompe (con gráficas reales).
   - El flywheel de **Cómputo → Caja/Clusters → Silicio → Ciencia Física**.
   - Uso exacto del capital Seed ($5M–$25M): 50% cómputo dedicado + 35% 3–5 ingenieros de compiladores/CUDA/investigación de élite + 15% infraestructura de validación y partnerships.
3. **Demo en Vivo de 90 Segundos:** Ver a EXAFORGE tomar un grafo PyTorch nuevo, diagnosticar el cuello de botella físico, evolucionar candidatos en paralelo y entregar un kernel verificado más rápido que `torch.compile` frente al inversor.
