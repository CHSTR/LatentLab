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
| Probes, robustez al ruido $\sigma$, descomposición de factores (`Bg A` vs `Task B`) y coloreo por etiqueta | **Requiere `metadata`** | Sin `metadata`, todas las vistas geométricas y `Flow` siguen funcionando igual. Con una columna de episodio, todos los CV (probes, robustez, factores, retención `Z ↔ L`) mantienen cada episodio en un solo fold. |
| Alineación entre corridas (Procrustes con datos retenidos) | **Sí, al comparar runs** | Con una columna de episodio en `metadata` (`episode`, `episode_id`, `traj_id`…) el split de ajuste/test no mezcla episodios. Con columnas de estado (`agent_xy`, `block_pose`) también mide el error en el espacio de estados. |
| Miniaturas en `Explore` | **Requiere `images`** | Opcional. Acepta `[N, H, W, 3]`, `[N, 3, H, W]` o `[N, H, W]` (float o uint8). |

### El concepto clave: el *Canary Batch* fijo
Para que las curvas entre `step 0`, `step 100`, `step 1000` (o entre **Baseline vs SIGReg vs SVReg**) sean comparables, **evalúa siempre exactamente las mismas $N$ muestras en el mismo orden**.

- **Regla práctica para $N$:** idealmente **$N > D$** (si el embedding tiene $D=384$, usa al menos $N \approx 256\text{–}512$). Si $N \le D$, `latentlab` te lo avisará y normalizará el rango por $\min(N-1, D)$, además de usar CKA insesgado (Song et al.).
- Para **comparar dos o más runs** (`SIGReg` vs `SVReg`), ambos deben haberse logueado sobre el mismo *canary batch* (mismo orden de filas), porque el `Cross-Run CKA`, la `kNN overlap` y la alineación Procrustes asumen filas alineadas.
- **Si el canary batch viene de video o trayectorias, guarda el id de episodio** en `metadata` (`"episode": ep_ids`). Frames consecutivos son casi duplicados: sin esa columna, cualquier evaluación con datos retenidos deja frames del mismo episodio a ambos lados del split. Para objetivos de estado con unidades mixtas, separa componentes interpretables, estandariza cada dimensión (los probes lo hacen por dimensión y reportan R² por componente) y codifica ángulos circulares como `(sin θ, cos θ)` en lugar de regresarlos linealmente.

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
    # Para world models / video: id de episodio y estado real (habilitan la alineación sin fuga)
    # "episode": episode_ids[:256].tolist(),
    # "agent_xy": agent_xy[:256].tolist(),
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
| **kNN overlap / Trustworthiness / Continuity** | Qué tanto se preservan los vecinos locales entre $L$ y $Z$ (distancia coseno sobre activaciones **centradas**). | `[0, 1]` | Valores bajos indican que el proyector reordenó quién es vecino de quién. Sin centrar, un *offset* común (cono) comprime todos los cosenos hacia 1 y los vecinos dejan de reflejar la geometría; `center=False` reproduce el comportamiento anterior. |

### A2. Probes: cómo se validan

Los probes lineal (ridge) y kNN se evalúan con validación cruzada:
- **CV agrupada por episodio.** Si `metadata` tiene una columna de episodio (`episode`, `episode_id`, `traj_id`… o `--group-col`), cada episodio cae entero en un fold. Con split por muestra, el frame vecino del mismo episodio queda en entrenamiento y el kNN lo "encuentra": infla sobre todo el kNN y fabrica alertas de información plegada (kNN ≫ lineal). En un ejemplo sintético tipo PushT, el R² de estado pasó de 0.998 (por muestra) a 0.61 (por episodio).
- **α por CV anidada.** El α del ridge se elige con una CV interna dentro de cada fold de entrenamiento; antes se elegía con las mismas predicciones que se reportaban (optimista).
- **IC por bootstrap de episodios.** Los frames de un episodio no son muestras independientes; el IC remuestrea episodios enteros y es más ancho, y más honesto.
- **Objetivos mal planteados.** Si las clases nunca aparecen en los folds de entrenamiento (el caso típico: probar el propio id de episodio con split por episodio), el probe devuelve `ill_posed` en vez de un puntaje. El reporte nunca elige el episodio ni columnas de tiempo como objetivo automático: prueba variables de estado (`agent_xy`, `block_pose`, `state`).
- **Factores por episodio.** En la descomposición `A` vs `B`, si un factor categórico es constante dentro de cada episodio (p. ej. un id de fondo por episodio), el split agrupado no tiene sentido y se usa uno por muestra (`group_split_skipped`).

### B. Geometría del espacio latente (Rango, dimensión real y cono)

| Métrica | Qué mide | En qué fijarse |
|---|---|---|
| **Effective Rank** (y `% of max obs`) | Número efectivo de dimensiones lineales activas (exponencial de la entropía de los valores propios). | Si cae fuerte hacia el final → **colapso dimensional** (`rank_collapse`). Si es muy bajo adentro y salta en el proyector → **colapso interno enmascarado** (`masked_collapse`). |
| **Rank LN** (`effective_rank_ln`) | El mismo rango tras estandarizar cada muestra entre features (un LayerNorm sin parámetros). | En *residual streams* pre-LN, el crecimiento de la norma y unos pocos canales con activaciones masivas hunden el rango crudo (≈1–3) aunque el siguiente LayerNorm los neutralice. Si el Rank cae entre bloques y el Rank LN no, no hay pérdida de información. El reporte usa este rango para elegir la capa crítica. |
| **Dead dims** | Fracción de dimensiones con std < $10^{-3}$ × la std RMS de la capa. | Relativo a la escala: activaciones pequeñas pero sanas ya no aparecen como muertas. |
| **TwoNN Intrinsic Dim (ID)** | Dimensión intrínseca **no lineal** local (Facco et al., 2017), estimada con $r_{2,i}/r_{1,i}$. | Mide los grados de libertad *reales* de la variedad de datos, independientemente de la curvatura. |
| **Manifold Folding Ratio** (`Eff. Rank / TwoNN ID`) | Compara el rango lineal contra la dimensión intrínseca real. | **> 2.8× con Effective Rank ≥ 4** dispara la alerta `manifold_folding` (*síndrome del fideo enrollado*). Dos matices: (1) TwoNN subestima la dimensión con pocas muestras, así que una Gaussiana del mismo $N, D$ ya da ≈1.5–2.5× (ver la fila de referencia del reporte); (2) en un mundo con pocos grados de libertad, un regularizador que isotropiza el latente **produce** folding alto por diseño. Solo es un problema si además el probe lineal cae frente al kNN o empeoran los outcomes. |
| **Anisotropy (Cone)** | Coseno promedio entre pares de muestras distintas (sin centrar). | **> 0.75** indica efecto cono estrecho (casi todas las muestras apuntan a la misma dirección). |
| **Centered Energy Fraction** | Fracción de energía que queda al restar la media del batch. | Invariante a la dimensión $D$. Valores muy bajos dicen que casi toda la norma es un *offset* constante común. |
| **$\alpha$-ReQ** | Pendiente de decaimiento del espectro en escala log-log. | Cola más plana (menor $\alpha$) = más capacidad espectral; caída empinada = colapso de cola. |

### C. Diagnósticos de regularizadores (SIGReg, SVReg, VICReg, Barlow Twins…)

| Métrica | Objetivo sano | Qué detecta |
|---|---|---|
| **Off-diag corr RMS** | Cercano a `0.0` ↓ | Redundancia/correlación entre canales (objetivo directo de VICReg / Barlow Twins / SVReg). |
| **Var uniformity CV** | Cercano a `0.0` ↓ | Si unas pocas dimensiones acaparan toda la varianza mientras otras están muertas. |
| **\|Excess Kurtosis\| / \|Skew\|** | Cercano a `0.0` ↓ | Qué tan Gaussianas son las marginales (0 = Gaussiana ideal). |
| **SIGReg $R_N$ (Eq. 4)** — `sigreg_rn` | Cercano a la referencia Gaussiana del mismo $N, D$ ↓ | $n \sum_j w_j \lvert\hat{\phi}(t_j) - e^{-t_j^2/2}\rvert^2$ con la discrepancia **compleja** (parte real e imaginaria, es decir, incluye la fase) en la grilla de LeJEPA $t_j = 5j/8$, $j \in [-8, 8]$, promediada sobre 48 direcciones aleatorias. Se calcula sobre el latente **centrado y escalado**: mide solo la *forma* de la distribución. La curva y `cf_mae` usan el módulo $\lvert\hat{\phi}\rvert$ (ciegos a la fase). |
| **SIGReg $R_N$ crudo** — `sigreg_rn_raw` | Diagnóstico de forma (no ordena regularizadores) | El mismo estadístico sobre el latente tal cual, como lo ve la pérdida SIGReg (con offset y escala). Si el crudo es mucho mayor que el de forma, la desviación es de media/escala, no de forma. Se compara solo contra la referencia Gaussiana del mismo $N, D$ con el mismo preprocesamiento; no se usa el piso analítico antiguo. |

### D. Diagnósticos de Chen (2026) — `arXiv:2612.26987`

| Métrica | Qué mide | En qué fijarse |
|---|---|---|
| **Readout Noise Robustness ($\sigma_{50}$)** | Nivel de ruido Gaussiano aditivo $\sigma$ necesario para que el score del probe caiga a la mitad sobre el azar. | **Trampa clásica:** un probe limpio puede dar `99%` y colapsar apenas $\sigma = 0.02$. Si $\sigma_{50} < 0.08$, alerta de **codificación microscópica frágil** (el señal útil está enterrado en amplitud minúscula). |
| **Factor Variance Decomposition ($h$-fraction)** | `h_fraction` $= 1 - $ varianza de $Z$ explicada por `A` (fuera de fold) $\approx \mathbb{E}[\operatorname{Var}(Z \mid A)] / \operatorname{Var}(Z)$, y `hijacking_ratio` $= v_A / (v_A + v_B)$ con la varianza única de la tarea `B`. | Detecta **secuestro por fondo (*background hijacking*)**: incluso con rango completo y `SIGReg R_N` perfecto, `Z` puede estar dominado por `A` (ej. color de fondo, cámara) y tener `h-fraction` muy bajo. |

### E. Salud interna de bloques y tokens

| Métrica | En qué fijarse |
|---|---|
| **Residual `\|\|Δ\|\|/\|\|x\|\|`** | Si es `< 0.02`, el bloque es casi identidad (`dead_block`). |
| **Token outlier (`max / median`)** | Si es `≥ 5.0×`, hay un token con norma gigante (*attention sink* / *register* — invisible tras global pooling). |
| **Token smooth cos** | Coseno promedio entre tokens de una misma muestra, **sin centrar**. Lo infla cualquier componente común (posicional, bias): por sí solo no prueba *over-smoothing*. |
| **Token DC fraction** (`token_dc_fraction`) | Fracción de la energía de los tokens que está en el token medio de cada muestra (1 = todos iguales). |
| **Token residual erank** (`token_residual_erank`) | Rango efectivo de los tokens tras restar el token medio de la muestra (0 = no queda nada). La alerta `oversmoothing` se emite solo si el coseno es `≥ 0.85` **y** este rango es bajo; con coseno alto y rango alto se emite `token_dc` (informativa: offset compartido, tokens aún diversos). Las capas de embedding (`patch_embed`, `stem`…) se omiten porque están antes de cualquier atención. |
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
| **Reg Penetration** | Mediana de $\|g_l^{\text{reg}}\|$ en el backbone dividida por $\|g^{\text{reg}}\|$ en la cabeza del regularizador. | Si es **`< 6%`**, alerta **`cosmetic_regularizer`** (el reporte usa `< 8%`): el proyector absorbe la penalización y el backbone casi no recibe señal. Si es **`≥ 500%`**, el reporte emite `grad_amplification`: no es "más penetración", sino normalizaciones (BN/LN) que amplifican el gradiente como $1/\sigma$ cuando la varianza previa es pequeña, o una cabeza con gradiente casi nulo. |

### G. Alineación entre corridas (Procrustes con datos retenidos)

Pregunta: **¿dos corridas (o una corrida y una referencia congelada) aprendieron la misma geometría, salvo una rotación?** CKA responde "se parecen globalmente"; esta métrica exige algo más fuerte y verificable: que una sola rotación ajustada en unas muestras recupere la pareja correcta de muestras **no vistas**.

Protocolo (`metrics.procrustes_retrieval`): split ajuste/test (por episodio si hay `groups`) → centrar con la media de ajuste y proyectar a `k` componentes principales por espacio (`k = min(d_a, d_b, n_fit // 4)`, porque una rotación tiene ≈k²/2 parámetros) → normalizar filas → $R = UV^\top$ de $\mathrm{SVD}(A^\top B)$ → ranking por coseno de todas las muestras de test, en ambas direcciones, repetido `n_repeats` veces.

| Métrica | Qué mide | En qué fijarse |
|---|---|---|
| **top-1 / top-10 / MRR** | Fracción de consultas cuya pareja real queda primera (o entre las 10 primeras) tras la rotación. | Compárala con **`chance`** (`k / n_test`) y con el **null permutado** (rotación ajustada sobre parejas barajadas: debe quedar en el azar). |
| **match_cos** | Coseno medio entre la consulta rotada y su pareja real. | Continuo: sigue separando corridas cuando top-1 se satura en 1.0. |
| **Gap de isometría** (`isometry_gap_top1`, `isometry_gap_cos`) | top-1 con un mapa lineal general (ridge, α por CV interna) menos top-1 con rotación. | **≥ 0.15**: los espacios están relacionados linealmente pero no por una rotación (escalas/cizalle distintos). Transferir latentes (p. ej. metas) con Procrustes sería incorrecto. |
| **Error en estado** (`state_err_top1`) | Distancia en el estado real entre la consulta y lo recuperado, dividida por la distancia media entre muestras. | 0 = perfecto, ≈1 = azar. Premia geometría de estado compartida aunque falle la identidad exacta del frame. |
| **Episodio top-1** (`group_top1`, con `group_chance`) | Fracción de top-1 que cae en el episodio correcto. | En video, los frames del mismo episodio son distractores casi idénticos: top-1 exacto es estricto; léelo junto a este número y al error en estado. |

**Trampas:**
- **Siempre contra un encoder sin entrenar (`step 0`).** Un encoder aleatorio conserva parte de la geometría de los píxeles y puede alinear muy por encima del azar; la mejora sobre esa fila es lo que cuenta.
- **Sin columna de episodio**, el split por muestra pone frames vecinos a ambos lados y sobreestima la alineación (aviso `no_groups`).
- Con $N$ pequeño respecto a $D$ el método reduce dimensión con PCA (aviso `pca_reduced`); con menos de 20 muestras de test el número es ruidoso (`few_test_samples`).

Dónde aparece: columnas `procrustes_*` por capa en `compare_runs` (y su campo `alignment` para la capa final, con veredictos `shared_geometry`, `no_shared_geometry`, `non_isometric_alignment`), las tarjetas del *Head-to-Head Pair* en `Compare`, y la sección **Alineación entre corridas** del reporte.


### H. Información espacial y atención por bloque (tokens, no solo el vector pooled)

Pregunta: **¿la variable no está en el encoder, o está en los patches y el readout (CLS/mean) la pierde?** Un probe sobre `H` pooled no distingue ambos casos. Esta sección sí, con tres piezas que no dependen del dataset (PushT, TwoRoom, Cube, …):

| Pieza | Qué mide | En qué fijarse |
|---|---|---|
| **Control positivo de píxeles** | R² del mismo probe agrupado sobre PCA de miniaturas 32×32 del canary. | Si los píxeles predicen el objetivo y ninguna capa lo hace → `not_extracted` (el encoder lo descarta). Si **nadie** lo predice, ni píxeles ni capas → `no_signal_anywhere`: revisa el objetivo antes de culpar al modelo. Es un control débil para objetos diminutos (32 px). |
| **Probe espacial** (`pooled` / `patch_mean` / `grid`) | Por capa con tokens: el vector pooled del pipeline, el promedio de patches y los patches promediados en una grilla `g×g` (`--grid-cells`, 4 por defecto) y concatenados. Tokens reducidos por PCA (16 dims) antes de guardar. | `grid − pooled` con IC pareado por episodio. Si es > 0 con IC que excluye 0 → `spatial_not_pooled`: **la información existe en los patches pero el readout no la recoge**. Ese caso se corrige en el pooling/regularizador, no en el encoder. La tabla *por profundidad* muestra en qué bloque aparece y dónde se pierde. |
| **Forma de la atención por bloque** | Por cabeza: entropía normalizada (1 = uniforme), entropía de la fila del CLS, masa hacia tokens prefijo (*sinks*), distancia media atendida en celdas (y normalizada por la diagonal) y redundancia entre cabezas. | Entropía ≈ 1 en todas las cabezas tras entrenar = atención que no discrimina. Masa prefijo alta = cabezas "aparcadas" en el CLS/registros. Redundancia ≈ 1 = cabezas duplicadas. |
| **Atención del CLS sobre objetos** | Masa de la fila del CLS sobre los patches de una máscara, dividida por el área de la máscara (*enrichment*; 1 = lo que daría atención uniforme), por cabeza, con IC bootstrap por episodio. | `cls_attends_object` si la mejor cabeza tiene IC > 1.5; `cls_ignores_object` si todas tienen IC < 1.2. Atención no es explicación: que el CLS mire el bloque no prueba que use su orientación; crúzalo con el probe espacial. |

**Cómo activarlo.** Con `LatentProbe`:

```python
probe = LatentProbe(
    model, layers=[...], pool="cls",
    capture_token_layers="auto",   # o una lista de capas; guarda tokens [N,T,D] → PCA [N,T,16]
    capture_attention=True,        # recalcula softmax(q kᵀ) desde las proyecciones; no modifica el modelo
    token_layout=None,             # inferido: prefijo (CLS/registros) + grilla cuadrada
)
```

Si escribes tu propio script con `store.log_step`, pasa los tokens y, si los tienes, los mapas de atención:

```python
store.log_step(step, activations,                      # lo de siempre ([N,D] pooled por capa)
               tokens={"encoder.layers.5": toks},        # [N,T,D] con CLS incluido, o [N,C,H,W] de una CNN
               attention={"encoder.layers.5": attn},     # [N,H,T,T] (o solo la fila del CLS [N,H,T])
               token_layout={"encoder.layers.5": {"grid": [14, 14], "num_prefix": 1}})  # opcional
```

Para obtener `attn` sin `output_attentions` (los kernels SDPA/Flash nunca materializan los pesos): `latentlab.attention.find_attention_modules(model, block_names, torch)` y `compute_attention(module, kind, args, kwargs, torch)` dentro de un forward hook con `with_kwargs=True`. Soporta `nn.MultiheadAttention`, ViT de HF (`query/key` en transformers < 5 y `q_proj/k_proj` en ≥ 5) y timm (`qkv`, con `q_norm/k_norm`). **No soporta** RoPE, sesgos relativos, ALiBi ni máscaras de atención: ahí pasa tú los pesos.

**Máscaras (nombres libres, una por objeto).** Se guardan una sola vez con el canary:

```python
from latentlab.masks import masks_from_colors, masks_from_points, masks_from_boxes
# PushT: colores fijos del renderer (ajusta tol si hay antialiasing)
store.set_masks(masks_from_colors(images_uint8, {"agent": (65, 105, 225), "block": (119, 136, 153)}, tol=40))
# TwoRoom: agente desde su posición (normalizada 0–1) y muros por caja
store.set_masks({"agent": masks_from_points(agent_xy, (H, W), radius=0.05),
                 "door": masks_from_boxes(door_boxes, (H, W))})
# Cube: caja 2D proyectada del cubo, o la máscara de segmentación del simulador
store.set_masks({"cube": masks_from_boxes(cube_boxes, (H, W))})
```

Los colores de arriba son ejemplos: verifica los de tu renderer con un frame. Sin máscaras, la sección muestra la forma de la atención pero no el enrichment.

**Trampas:**
- **Layout.** La inferencia prueba 0, 1, 5 y 2 tokens prefijo con una grilla cuadrada. Imágenes no cuadradas, varias vistas o tokens de acción/tiempo concatenados necesitan `token_layout` explícito; si no, la capa cae a `sequence` y no hay grilla ni enrichment.
- **Memoria.** Tokens PCA en float16: N×T×16×2 bytes por capa (≈ 3 MB para N=512, T=197). La atención solo guarda la fila del CLS y las estadísticas.
- **Step 0.** Un ViT sin entrenar ya tiene información espacial en los patches (embeddings posicionales + proyección de píxeles). La diferencia con esa fila es lo que cuenta; los avisos excluyen las corridas `step 0`.
- **Dimensión.** La grilla tiene `g²×16` features y el promedio de patches 16. Si la capa no tiene vector pooled guardado, el *pooled* es el CLS en PCA-16. Ridge con α por CV anidada limita la ventaja de tener más features, pero la comparación más limpia para "¿importa dónde?" es `grid` vs `patch_mean` (misma información, con y sin posición).
- `--no-spatial` desactiva toda la sección.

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

3. Genera el reporte comparativo (Markdown o JSON). Con varias corridas incluye la sección de alineación Procrustes contra una corrida de referencia:

```bash
python3 -m latentlab report \
  --runs "Baseline=./runs/baseline" "SIGReg=./runs/sigreg" "Init=./runs/step0" \
  --probe-targets agent_xy block_pose \
  --group-col episode \
  --state-col agent_xy block_pose \
  --align-ref Baseline \
  --output report.md
```

`--group-col` se autodetecta si la columna se llama `episode`, `episode_id`, `traj_id`, `trajectory`, `sequence_id`…; `--state-col` usa por defecto los probe targets numéricos; `--no-align` omite la sección. `serve` acepta también `--group-col` y `--state-col` para el *Head-to-Head Pair*.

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
3. **`Explore`:** Proyección 2D/3D (`PCA`, `t-SNE`, `UMAP`) **alineada por Procrustes** entre capas. Usa el slider inferior (`←`/`→` o `▶`) para ver cómo se deforman los clusters desde la entrada hasta `Z`, coloreado por `Hidden error`, `kNN distortion`, norma real `||x||₂` o cualquier columna de `metadata`. Haz clic en un punto para inspeccionar su miniatura, mapa de tokens y vecinos perdidos/nuevos. El botón **`⟿ Trajectory`** abre un reproductor temporal: recorre los frames consecutivos de un episodio (del #1 al #k) y dibuja su ruta en la proyección, con el frame actual en rojo intenso y los anteriores degradándose (estela de 5, 10, 20 frames o la ruta completa). El episodio se detecta por la columna `episode`/`episode_id`/`traj_id`… y el orden por `t`/`timestep`/`frame` si existe (si no, por orden de filas; sin columna de episodio recorre todas las filas en orden). Puedes cambiar de capa con la ruta fija para ver cómo se deforma la trayectoria con la profundidad. Atajos: <kbd>Espacio</kbd> reproduce/pausa, <kbd>,</kbd> <kbd>.</kbd> retroceden/avanzan un frame, clic en un punto salta a su episodio y frame.
4. **`Training`:** Heatmap `step × depth` para cualquier métrica (incluyendo `TwoNN ID`, `Manifold Folding`, `Grad Conflict cos` y `Log₁₀(Reg/Task)`) junto con tus escalares de entrenamiento. Clic en cualquier fila salta directo a ese checkpoint.
5. **`Compare (N)`:** Título editable, tarjetas con checkboxes para aislar subconjuntos (ej. solo `SIGReg vs SVReg`), tabla **Leaderboard** (resaltando el mejor valor por columna), curvas superpuestas por profundidad y matriz `Cross-Run Unbiased CKA` para cualquier par de runs. Las tarjetas del par muestran además **Procrustes top-1 con datos retenidos** (con su nivel de azar), el **gap de isometría** y, si configuraste `--state-col`, el **error en estado**.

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
| El rango cae entre bloques de un ViT | Reporte → tabla `Flow` (`Rank` vs `Rank LN`) | Si `Rank LN` no cae, es crecimiento de norma o activaciones masivas, no pérdida de información. |
| Dos regularizadores con rango y `R_N` parecidos: ¿aprendieron lo mismo? | `Compare → Head-to-Head Pair` o reporte → *Alineación* | Procrustes top-1 alto = misma geometría salvo rotación; cerca del azar = geometrías distintas; gap de isometría ≥ 0.15 = relación lineal no ortogonal. Compara siempre contra `step 0`. |
| Alertas de "información plegada" (kNN ≫ lineal) en datos de video | Reporte → encabezado de probes | Verifica que diga *CV agrupada por episodio*. Si dice *CV por muestra*, la brecha puede ser fuga entre frames vecinos. |
| El reporte declara un "ganador" de probe | Reporte → *Comparativa rápida* | Si aparece **empate estadístico**, los IC 95% se solapan y la diferencia no es concluyente con ese $N$. |

---

## 7. Buenas prácticas y errores comunes

- **Usa un *canary batch* fijo y representativo.** Si cambias de batch en cada step, los saltos en `Hidden Variance` o `Grad Conflict` pueden ser ruido de muestreo.
- **No llames `losses_fn` en cada iteración de entrenamiento.** Cada $100\text{–}500$ steps sobre el *canary batch* tiene un overhead despreciable y da curvas muy limpias.
- **Verifica `eval_mode`:** usa `eval_mode=True` para evaluar checkpoints congelados y `eval_mode=False` si no quieres alterar estadísticas durante el loop (de todas formas `LatentProbe` siempre restaura `model.training` y nunca altera `.grad`).
- **Para comparar dos runs distintos:** mantén exactamente los mismos `N` ejemplos en el mismo orden.
- **Guarda el episodio y el estado real en `metadata`.** Habilitan splits sin fuga (alineación) y errores medidos en el estado, no solo en identidad de muestra.
- **Loguea un `step 0`.** Es el nulo natural de casi todas las métricas comparativas: probes, CKA y alineación de un encoder sin entrenar ya están lejos del azar.
- **Los intervalos de geometría vienen de un bootstrap centrado en la estimación.** Remuestrear con reemplazo duplica ≈37% de las filas y sesga el rango (hacia abajo) y `R_N` (hacia arriba); el IC usa la dispersión del bootstrap desplazada para que su mediana coincida con la estimación (`bias` informa el sesgo).
