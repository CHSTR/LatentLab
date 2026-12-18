# Guía completa de `latentlab`

**Observatorio universal de representaciones internas para encoders de deep learning (offline y durante entrenamiento).**

`latentlab` responde una pregunta concreta:

> **¿Qué está pasando dentro del encoder que la proyección final (`Z`) no deja ver?**

Esta guía explica paso a paso:
1. Cómo se conecta con tus datasets (qué es automático y qué debes entregarle tú).
2. Qué significa cada métrica y **en qué fijarte** para diagnosticar problemas reales.
3. Cómo integrarlo con **modelos ya entrenados**, **durante el entrenamiento**, **comparando regularizadores** y **sin PyTorch (NumPy/JAX)**.
4. Cómo leer cada pestaña de la interfaz web (`Overview`, `Flow`, `Explore`, `Training`, `Compare`).

---

## 1. ¿Cómo se liga con los datasets? ¿Es automático?

### Respuesta corta
**La instrumentación del modelo y las métricas geométricas son automáticas.**  
**La selección de datos (*canary batch*) y las etiquetas/metadatos (`metadata`, `images`, `texts`) son opcionales y los pasas tú.**

| Qué | ¿Automático? | Notas |
|---|---|---|
| Descubrimiento de capas (`layers="auto"`) | **Sí** | Detecta bloques en `Sequential`/`ModuleList`, submódulos de nivel superior y omite `nn.Identity`. |
| Reducción de formas (`[B,D]`, `[B,T,D]`, `[B,C,H,W]`) | **Sí** | Aplica pooling (`mean`, `cls`, `last`, `max`) y calcula mapas de normas por token o patch espacial. |
| Topología del modelo (cadenas, *skips*, ramas tipo JEPA) | **Sí** | Se reconstruye en el forward vía `grad_fn` (y con fallback por IDs de tensores en `no_grad`). |
| Métricas geométricas, CKA, `TwoNN`, `SIGReg R_N`, retención `L ↔ Z` y alertas | **Sí** | Se precalculan al guardar cada step en `summary.json`. |
| Gradientes `Task vs Reg` | **Semi-automático** | Solo se calculan si pasas `losses_fn=...` en `probe.log_step(...)`. |
| *Canary batch* (muestras del dataset) | **Tú lo eliges** | Debe ser un subconjunto **fijo** de tu dataset de validación/entrenamiento. |
| Probes, robustez al ruido $\sigma$, descomposición de factores (`Bg A` vs `Task B`) y coloreo por etiqueta | **Requiere `metadata`** | Sin `metadata`, todas las vistas geométricas y `Flow` siguen funcionando igual. |
| Miniaturas en `Explore` | **Requiere `images`** | Opcional. Acepta `[N, H, W, 3]`, `[N, 3, H, W]` o `[N, H, W]` (float o uint8). |

### El concepto clave: el *Canary Batch* fijo
Para que las curvas entre `step 0`, `step 100`, `step 1000` (o entre **Baseline vs SIGReg vs SVReg**) sean comparables, **evalúa siempre exactamente las mismas $N$ muestras en el mismo orden**.

- **Regla práctica para $N$:** idealmente **$N > D$** (si el embedding tiene $D=384$, usa al menos $N \approx 256\text{–}512$). Si $N \le D$, `latentlab` te lo avisará y normalizará el rango por $\min(N-1, D)$, además de usar CKA insesgado (Song et al.).
- Para **comparar dos o más runs** (`SIGReg` vs `SVReg`), ambos deben haberse logueado sobre el mismo *canary batch* (mismo orden de filas), porque el `Cross-Run CKA` y la `kNN overlap` asumen filas alineadas.

### Ejemplo: extraer un *canary batch* desde cualquier `DataLoader`

```python
import torch

# Supón que val_loader devuelve (imgs, labels) o un diccionario
batch_imgs, batch_labels = next(iter(val_loader))

# Si las imágenes están normalizadas con ImageNet, puedes guardarlas igual:
# latentlab las reescala automáticamente para generar miniaturas visibles.
canary_x = batch_imgs[:256]
canary_meta = {
    "class_id": batch_labels[:256].tolist(),
    # Puedes añadir cualquier otro factor que quieras probar:
    # "lighting": lighting_ids[:256].tolist(),
    # "background": bg_ids[:256].tolist(),
    # "angle": angles[:256].tolist(),
}
canary_images = canary_x.numpy()  # opcional, para miniaturas en Explore
```

> **Tip:** si tu dataset devuelve diccionarios (ej. `{"pixel_values": ..., "input_ids": ...}`) o pares de vistas (JEPA), pasa `forward_fn=lambda model, batch: model(batch["pixel_values"])` o `extract_inputs=lambda raw: raw["pixel_values"]`.

---

## 2. Guía de métricas y en qué fijarse

### A. ¿Qué oculta `Z`? (Retención direccional)
Compara cada capa interna $L$ contra la capa de referencia final $Z$ mediante regresión Ridge validada cruzadamente (5-fold CV).

| Métrica | Qué mide | Rango | En qué fijarse |
|---|---|---|---|
| **Hidden Variance** $1 - R^2(Z \to L)$ | Fracción de la varianza de la capa interna $L$ que **no** se puede reconstruir linealmente desde $Z$. | `[0, 1]` | Alta (`> 35%`) indica información que existe adentro pero `Z` perdió. |
| **Predictability** $R^2(L \to Z)$ | Qué tan bien predice $L$ a la salida final $Z$. | `[0, 1]` | Si $R^2(L \to Z)$ es **alto** y Hidden Variance es **alta**, hay un **cuello de botella unidireccional** (la red lo sabía y lo tiró). |
| **Unbiased Linear CKA** | Similitud geométrica entre dos capas (insensible a rotación/escala y robusta cuando $N \ll D$). | `[0, 1]` | Úsala para detectar saltos bruscos entre bloques o para comparar runs (`Cross-Run CKA`). |
| **kNN overlap / Trustworthiness / Continuity** | Qué tanto se preservan los vecinos locales entre $L$ y $Z$. | `[0, 1]` | Valores bajos indican que el proyector reordenó quién es vecino de quién. |

### B. Geometría del espacio latente (Rango, dimensión real y cono)

| Métrica | Qué mide | En qué fijarse |
|---|---|---|
| **Effective Rank** (y `% of max obs`) | Número efectivo de dimensiones lineales activas (exponencial de la entropía de los valores propios). | Si cae fuerte hacia el final → **colapso dimensional** (`rank_collapse`). Si es muy bajo adentro y salta en el proyector → **colapso interno enmascarado** (`masked_collapse`). |
| **TwoNN Intrinsic Dim (ID)** | Dimensión intrínseca **no lineal** local (Facco et al., 2017), estimada con $r_{2,i}/r_{1,i}$. | Mide los grados de libertad *reales* de la variedad de datos, independientemente de la curvatura. |
| **Manifold Folding Ratio** (`Eff. Rank / TwoNN ID`) | Compara el rango lineal contra la dimensión intrínseca real. | **> 2.8× con Effective Rank ≥ 4** dispara la alerta `manifold_folding` (*síndrome del fideo enrollado*): el rango lineal se ve alto solo porque una variedad de baja dimensión se dobló en muchas direcciones. |
| **Anisotropy (Cone)** | Coseno promedio entre pares de muestras distintas (sin centrar). | **> 0.75** indica efecto cono estrecho (casi todas las muestras apuntan a la misma dirección). |
| **Centered Energy Fraction** | Fracción de energía que queda al restar la media del batch. | Invariante a la dimensión $D$. Valores muy bajos dicen que casi toda la norma es un *offset* constante común. |
| **$\alpha$-ReQ** | Pendiente de decaimiento del espectro en escala log-log. | Cola más plana (menor $\alpha$) = más capacidad espectral; caída empinada = colapso de cola. |

### C. Diagnósticos de regularizadores (SIGReg, SVReg, VICReg, Barlow Twins…)

| Métrica | Objetivo sano | Qué detecta |
|---|---|---|
| **Off-diag corr RMS** | Cercano a `0.0` ↓ | Redundancia/correlación entre canales (objetivo directo de VICReg / Barlow Twins / SVReg). |
| **Var uniformity CV** | Cercano a `0.0` ↓ | Si unas pocas dimensiones acaparan toda la varianza mientras otras están muertas. |
| **\|Excess Kurtosis\| / \|Skew\|** | Cercano a `0.0` ↓ | Qué tan Gaussianas son las marginales (0 = Gaussiana ideal). |
| **SIGReg $R_N$ (Eq. 4)** | Cercano al **finite-$N$ floor** ↓ | Discrepancia exacta de la función característica empírica $\|\hat{\phi}(t)\|$ frente a $\exp(-t^2/2)$ en $t \in [0, 5]$ (Chen, 2026). Compara siempre contra el `floor` de una Gaussiana del mismo $N$. |

### D. Diagnósticos de Chen (2026) — `arXiv:2612.26987`

| Métrica | Qué mide | En qué fijarse |
|---|---|---|
| **Readout Noise Robustness ($\sigma_{50}$)** | Nivel de ruido Gaussiano aditivo $\sigma$ necesario para que el score del probe caiga a la mitad sobre el azar. | **Trampa clásica:** un probe limpio puede dar `99%` y colapsar apenas $\sigma = 0.02$. Si $\sigma_{50} < 0.08$, alerta de **codificación microscópica frágil** (el señal útil está enterrado en amplitud minúscula). |
| **Factor Variance Decomposition ($h$-fraction)** | Estima $h = \mathbb{E}[\operatorname{Var}(Z \mid A)]$ (varianza no explicada por un factor lento/fondo `A`) y la varianza única de la tarea `B`. | Detecta **secuestro por fondo (*background hijacking*)**: incluso con rango completo y `SIGReg R_N` perfecto, `Z` puede estar dominado por `A` (ej. color de fondo, cámara) y tener `h-fraction` muy bajo. |

### E. Salud interna de bloques y tokens

| Métrica | En qué fijarse |
|---|---|
| **Residual `\|\|Δ\|\|/\|\|x\|\|`** | Si es `< 0.02`, el bloque es casi identidad (`dead_block`). |
| **Token outlier (`max / median`)** | Si es `≥ 5.0×`, hay un token con norma gigante (*attention sink* / *register* — invisible tras global pooling). |
| **Token smooth cos** | Si es `≥ 0.85`, todos los tokens/patches de una misma imagen apuntan igual (*over-smoothing*). |
| **BN var drift** | Si `batch_var / running_var` es `> 2.5×` o `< 0.4×`, las representaciones en *train* y *eval* divergen fuerte. |

### F. Guerra de gradientes (`Task vs Regularizer`) — Pestaña `Flow`
Al entrenar con $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda \, \mathcal{L}_{\text{reg}}$, se miden por separado respecto a cada activación $h_l$:
$$g_l^{\text{task}} = \nabla_{h_l}\mathcal{L}_{\text{task}}, \qquad g_l^{\text{reg}} = \nabla_{h_l}(\lambda\,\mathcal{L}_{\text{reg}})$$

| Métrica | Qué mide | Interpretación rápida |
|---|---|---|
| **Grad Cosine** $\cos(g_l^{\text{task}}, g_l^{\text{reg}})$ | Dirección relativa entre tarea y regularizador. | **$\approx +1$** (verde): cooperan. **$\approx 0$** (gris): ortogonales *(régimen sano)*. **$< -0.25$** (rojo): **guerra activa**. |
| **Reg / Task Ratio** ($\rho_l$) | Magnitud relativa $\|g_l^{\text{reg}}\| / \|g_l^{\text{task}}\|$. | Peso *efectivo* real del regularizador en esa capa (no el $\lambda$ nominal). Si $\rho_l \ge 5\times$ y $\cos < 0.15$ → **ahogamiento de la tarea (`task_drowning`)**. |
| **Energy Cancelled** | $1 - \|g_t + g_r\| / (\|g_t\| + \|g_r\|)$. | Qué porcentaje de la energía de gradiente se destruye por cancelación mutua. |
| **Conflicting Samples** | Fracción de muestras del batch con $\cos < -0.1$. | Distingue un conflicto generalizado (`98%`) de unos pocos outliers (`5%`). |
| **Reg Penetration** | Mediana de $\|g_l^{\text{reg}}\|$ en el backbone dividida por $\|g^{\text{reg}}\|$ en la cabeza del regularizador. | Si es **`< 6%`**, alerta **`cosmetic_regularizer`**: el proyector absorbe la penalización y el backbone casi no recibe señal. |

---

## 3. Cómo leer la pestaña `Flow` en 2 segundos

En vez de mostrar cientos de operaciones sueltas, **`Flow`** muestra los bloques hookeados (`stem`, `blocks.*`, `predictor`, `projector`) conectados a `L_task` y `L_reg`, con **dos cintas animadas que viajan hacia atrás** (**azul** = `∇Task`, **naranja** = `∇Reg`, grosor proporcional a la norma):

- **Régimen sano:** bloques grises (`⊥`) o verdes, cinta azul y naranja llegando juntas al backbone (`penetration` razonable).
- **Regularizador cosmético:** cinta naranja gruesa en `projector`, pero al cruzar al backbone se vuelve un hilo punteado casi invisible (`penetration ≈ 1%`).
- **Guerra activa (`High λ`):** bloques en **rojo** con badge `⚔ -0.70`, dial polar con ángulo $\theta > 110^\circ$ y alto `%` de energía cancelada.

> **Tip:** si estás comparando runs, activa **`Compare 2`** dentro de `Flow` para ver dos grafos apilados (ej. `Gradient War` vs `Cosmetic Regularizer`) y usa **`▶ Play`** en el slider inferior para ver cómo evoluciona el conflicto a lo largo del entrenamiento.

---

## 4. Cómo integrarlo paso a paso

### Caso A: Modelo ya entrenado (offline, 3 líneas)

Funciona con cualquier `nn.Module` (ViT, DINOv2 congelado, ResNet, MLP, encoder propio):

```python
import latentlab

store = latentlab.inspect(
    model,
    canary_x,                       # tensor [N, ...] o DataLoader (con is_loader=True)
    output_dir="./runs/dinov2_eval",
    layers="auto",                  # o lista explícita ["blocks.0", "blocks.5", "blocks.11"]
    pool="auto",                    # "mean" | "cls" | "last" | "max"
    eval_mode=True,                 # pone el modelo en eval() y restaura su estado después
    metadata={"class_id": labels},  # opcional: habilita probes, robustez σ y factores
    images=raw_images,              # opcional: habilita miniaturas
    launch=True,                    # abre el observatorio en http://127.0.0.1:8765/
)
```

Para modelos que reciben inputs estructurados (o un encoder JEPA donde quieres elegir qué rama observar):

```python
store = latentlab.inspect(
    jepa_model,
    canary_batch,
    output_dir="./runs/jepa_eval",
    layers=["context_encoder.blocks.0", "context_encoder.blocks.5", "predictor", "projector"],
    forward_fn=lambda m, x: m(x)["emb"],  # o devuelve un dict y el probe extrae el tensor primario
    metadata={"class_id": labels, "background": bg_ids},
    launch=True,
)
```

---

### Caso B: Durante el entrenamiento (en vivo + guerra de gradientes)

```python
from latentlab import LatentProbe, RunStore

# 1. Crea el store y adjunta tu canary batch fijo una sola vez
store = RunStore("./runs/exp_sigreg", name="vit_sigreg")
store.set_samples(
    len(canary_x),
    metadata={"class_id": canary_y, "background": canary_bg},
    images=canary_images,  # opcional
)

# 2. Instancia el probe (eval_mode=False para no alterar BN/Dropout del loop,
#    el probe siempre restaura model.training y no toca .grad de los parámetros)
probe = LatentProbe(
    model,
    layers="auto",  # o lista explícita ["stem", "block_0", "block_1", "predictor", "projector"]
    eval_mode=False,
)

# 3. Dentro del loop de entrenamiento, loguea cada K steps
for step, (x, y) in enumerate(train_loader):
    loss = train_step(model, x, y)

    if step % 200 == 0:
        probe.log_step(
            store,
            step=step,
            batch_or_loader=canary_x,
            # Opcional: activa captura de conflicto de gradientes Task vs Reg (#5)
            # No modifica .grad ni afecta tu optimizer.step()
            losses_fn=lambda out: {
                "task": compute_task_loss(out, canary_y),
                "reg": lam_reg * compute_reg_loss(out),
                "task_label": "L_pred",
                "reg_label": "L_SIGReg",
            },
            scalars={"loss": float(loss.item())},
        )
```

> Si necesitas el tensor intermedio de una capa específica para calcular una pérdida auxiliar (ej. `L_recon` sobre `backbone_norm`), `losses_fn` también acepta **2 argumentos**: `losses_fn=lambda out, acts: {...}` donde `acts["backbone_norm"]` es el tensor vivo con `grad_fn`.

En **otra terminal**, mientras el entrenamiento sigue corriendo:

```bash
python3 -m latentlab serve --run ./runs/exp_sigreg --port 8765
```

Abre `http://127.0.0.1:8765/` y activa el toggle **`Live`** arriba a la derecha (refresca cada 3 segundos y salta automáticamente a los nuevos steps).

---

### Caso C: Comparar múltiples regularizadores (Baseline vs SIGReg vs SVReg vs VICReg)

1. Entrena (o evalúa) cada variante logueando a su propio directorio (`./runs/baseline`, `./runs/sigreg`, `./runs/svreg`, `./runs/vicreg`) **usando exactamente el mismo `canary_x` y `canary_meta`**.
2. Lanza el comparador multi-run con etiquetas claras y un título:

```bash
python3 -m latentlab serve \
  --title "ViT-S Regularizer Benchmark" \
  --runs \
    "Baseline=./runs/baseline" \
    "SIGReg=./runs/sigreg" \
    "SVReg=./runs/svreg" \
    "VICReg=./runs/vicreg"
```

También puedes probar los benchmarks integrados en segundos:

```bash
# 4 regularizadores lado a lado (Baseline vs SIGReg vs SVReg vs VICReg)
python3 -m latentlab demo --output ./reg_bench --compare-regularizer --serve

# Trampa de Chen (2026): fondo lento A vs tarea B (SIGReg vs SVReg vs Fixed-Target)
python3 -m latentlab demo --output ./paper_trap --paper-trap --serve

# Guerra de gradientes en JEPA bifurcado (Balanced vs Cosmetic vs High λ)
python3 -m latentlab demo --output ./grad_war --grad-war --serve
```

---

### Caso D: Sin PyTorch (NumPy / JAX / arrays precomputados)

No requiere PyTorch:

```python
from latentlab import RunStore, serve

store = RunStore("./runs/jax_exp", name="jax_encoder")
store.set_samples(N, metadata={"class_id": labels, "nuisance": nuisance})
store.log_step(
    step=0,
    activations={"enc_0": arr_0, "enc_2": arr_2, "pred": arr_pred, "proj": arr_proj},
    edges=[("enc_0", "enc_2"), ("enc_2", "pred"), ("enc_2", "proj")],  # opcional para Flow
    scalars={"loss": 0.42},
)
serve(store)
```

---

## 5. Recorrido por las 5 pestañas de la UI

1. **`Overview`:** Diagnóstico automático en 1 línea arriba (desplegable a todos los hallazgos), riel de capas, 4 KPIs clave (`Hidden %`, `Effective Rank / TwoNN ID`, `Anisotropy`, `Unbiased CKA vs Z`), selector de lentes (`Hidden`, `Probes`, `Readout σ`, `Factors`, `Geometry`, `Gradients`, `SIGReg CF`, `Spectrum`), matriz CKA interactiva y comparación de pares (`A → B`).
2. **`Flow`:** Grafo semántico del modelo con lentes `Gradients`, `Geometry` e `Information`, flujos inversos `∇Task`/`∇Reg`, dial polar de ángulo $\theta$, sparkline de evolución del bloque, modo `Compare 2` y scrubber de steps con `▶ Play`.
3. **`Explore`:** Proyección 2D/3D (`PCA`, `t-SNE`, `UMAP`) **alineada por Procrustes** entre capas. Usa el slider inferior (`←`/`→` o `▶`) para ver cómo se deforman los clusters desde la entrada hasta `Z`, coloreado por `Hidden error`, `kNN distortion`, norma real `||x||₂` o cualquier columna de `metadata`. Haz clic en un punto para inspeccionar su miniatura, mapa de tokens y vecinos perdidos/nuevos.
4. **`Training`:** Heatmap `step × depth` para cualquier métrica (incluyendo `TwoNN ID`, `Manifold Folding`, `Grad Conflict cos` y `Log₁₀(Reg/Task)`) junto con tus escalares de entrenamiento. Clic en cualquier fila salta directo a ese checkpoint.
5. **`Compare (N)`:** Título editable, tarjetas con checkboxes para aislar subconjuntos (ej. solo `SIGReg vs SVReg`), tabla **Leaderboard** (resaltando el mejor valor por columna), curvas superpuestas por profundidad y matriz `Cross-Run Unbiased CKA` para cualquier par de runs.

---

## 6. Checklist rápido de diagnóstico

| Síntoma que ves | Qué mirar primero | Acción sugerida |
|---|---|---|
| Probe limpio `95%+`, downstream real malo | `Overview → Readout σ` | Si $\sigma_{50} < 0.08$, es codificación frágil; revisa `λ` o añade objetivo predictivo fijo. |
| `SIGReg R_N` perfecto y rango alto, pero mala generalización | `Overview → Factors` | Si `h-fraction` es bajo, el fondo lento `A` secuestró el espacio latente. |
| `Effective Rank` alto en un bloque que debería ser simple | `Overview → KPI #2` / `Flow (Geometry)` | Si `Manifold Folding > 2.8×`, hay curvatura (*fideo enrollado*) más que información real. |
| `projector` sano pero backbone colapsado | `Flow (Gradients)` / `Compare` | Si `penetration < 6%` (`cosmetic_regularizer`), reduce la profundidad/capacidad del proyector o regulariza directo sobre el backbone. |
| Loss estancada o oscilando al subir `λ` | `Flow (Gradients)` / `Training (Grad Conflict)` | Si ves bloques rojos con `cos < -0.25` y `energy cancelled > 40%`, baja `λ`, usa *warmup* del regularizador o separa las ramas con *stop-grad*. |
| Un bloque tiene una caída rara solo en ViT/CNN | `Explore` (clic en outlier) + `Block Health` | Revisa `Token outlier` (*attention sink*) y `BN var drift`. |

---

## 7. Buenas prácticas y errores comunes

- **Usa un *canary batch* fijo y representativo.** Si cambias de batch en cada step, los saltos en `Hidden Variance` o `Grad Conflict` pueden ser ruido de muestreo.
- **No llames `losses_fn` en cada iteración de entrenamiento.** Cada $100\text{–}500$ steps sobre el *canary batch* tiene un overhead despreciable y da curvas muy limpias.
- **Verifica `eval_mode`:** usa `eval_mode=True` para evaluar checkpoints congelados y `eval_mode=False` si no quieres alterar estadísticas durante el loop (de todas formas `LatentProbe` siempre restaura `model.training` y nunca altera `.grad`).
- **Para comparar dos runs distintos:** mantén exactamente los mismos `N` ejemplos en el mismo orden.
