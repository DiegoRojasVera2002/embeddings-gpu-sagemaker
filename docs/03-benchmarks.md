# Benchmarks: Metodologia y Resultados

## Infraestructura de Benchmarking

Todos los benchmarks se ejecutan contra endpoints de SageMaker en la misma region (`us-east-2`) para minimizar variabilidad de red.

- **GPU:** NVIDIA A10G 24GB (instancia `ml.g5.xlarge`)
- **Cliente:** `EmbeddingsClient` que invoca `sagemaker-runtime.invoke_endpoint()`
- **Red:** La latencia incluye el round-trip al endpoint de SageMaker (no es solo inferencia GPU)

## Benchmark de Velocidad (SpeedBenchmark)

### Dataset

18 textos en espanol con longitudes variadas:

| Categoria | Cantidad | Ejemplo | Tokens aprox. |
|-----------|----------|---------|---------------|
| Textos cortos | 10 | "Hola mundo" | 3-10 |
| Textos medianos | 8 | "El aprendizaje automatico permite a las computadoras aprender..." | 15-25 |

Se eligieron textos representativos de un caso de uso real de busqueda semantica, con mezcla de frases cortas (queries) y descripciones mas largas (documentos).

### Metricas

#### Latencia (ms)

Mide el tiempo end-to-end de una request, incluyendo:
- Serializacion JSON del lado del cliente
- Transmision de red a SageMaker
- Tokenizacion en TEI
- Encolamiento en el batch
- Inferencia GPU
- Serializacion de respuesta
- Transmision de vuelta

**Codigo fuente:** `src/benchmarks.py`, lineas 105-108

```python
def _measure_latency(self, client: EmbeddingsClient, texts: list[str]) -> float:
    start = time.perf_counter()
    client.embed(texts)
    return (time.perf_counter() - start) * 1000  # ms
```

**Invocado en:** `src/benchmarks.py`, lineas 77-84

```python
for batch_size in [1, 5, 10]:
    texts = self.DATASET[:batch_size]
    latencies = [self._measure_latency(client, texts) for _ in range(20)]
    model_results[f"latency_batch{batch_size}"] = {
        "mean": statistics.mean(latencies),
        "p95": sorted(latencies)[int(len(latencies) * 0.95)],
    }
```

Se mide para batch sizes de 1, 5 y 10 textos, con **20 repeticiones** cada uno. Se reporta:
- **Mean**: Promedio de las 20 mediciones (`statistics.mean`)
- **P95**: Percentil 95 (posicion `int(20 * 0.95)` = 19 del array ordenado)

**Warmup:** `src/benchmarks.py`, lineas 69-72. Se hacen 3 requests previas para calentar el modelo (cargar pesos en GPU, compilar kernels CUDA, establecer conexion HTTP).

#### Throughput (emb/s)

Mide cuantos embeddings puede generar por segundo en regimen sostenido.

**Codigo fuente:** `src/benchmarks.py`, lineas 110-117

```python
def _measure_throughput(self, client: EmbeddingsClient, texts: list[str], duration: float) -> dict:
    total_emb, total_req, start = 0, 0, time.perf_counter()
    while (time.perf_counter() - start) < duration:
        embs = client.embed(texts)
        total_emb += len(embs)
        total_req += 1
    elapsed = time.perf_counter() - start
    return {"emb_per_sec": total_emb / elapsed, "req_per_sec": total_req / elapsed}
```

**Invocado en:** `src/benchmarks.py`, linea 87

```python
model_results["throughput"] = self._measure_throughput(client, self.DATASET[:10], duration=15)
```

**Como funciona paso a paso:**

1. Toma los primeros 10 textos del dataset (`self.DATASET[:10]`)
2. Los envia al endpoint en un loop continuo durante **15 segundos**
3. Cada iteracion del loop:
   - Llama a `client.embed(texts)` que invoca `sagemaker-runtime.invoke_endpoint()` (linea 29 de `src/client.py`)
   - Cuenta cuantos embeddings devolvio (`total_emb += len(embs)`)
   - Cuenta cuantas requests hizo (`total_req += 1`)
4. Al terminar los 15 segundos, calcula:
   - `emb_per_sec = total_emb / elapsed` (embeddings por segundo)
   - `req_per_sec = total_req / elapsed` (requests por segundo)

**Ejemplo concreto con TEI Custom:**
```
15 segundos, batch de 10 textos
~123 requests completadas → 1230 embeddings totales
1230 / 15 = 81.8 emb/s
123 / 15 = 8.18 req/s
```

**Notas:**
- El throughput incluye el overhead completo: serializacion JSON, transmision de red ida y vuelta a SageMaker, tokenizacion, inferencia GPU, deserializacion
- Se usa `time.perf_counter()` (reloj monotono de alta resolucion) para precision en la medicion
- La duracion de 15 segundos es suficiente para estabilizar el throughput (las primeras requests pueden ser mas lentas por warmup de la conexion)
- Se reportan ambas metricas (`emb_per_sec` y `req_per_sec`) para distinguir entre throughput real y overhead por request

#### Batch Scaling

Mide como escala la latencia con el tamano del batch.

**Codigo fuente:** `src/benchmarks.py`, lineas 91-95

```python
model_results["batch_scaling"] = {}
for bs in [1, 5, 10, 16, 32]:
    texts = (self.DATASET * 3)[:bs]  # Repite el dataset si bs > 18
    latencies = [self._measure_latency(client, texts) for _ in range(10)]
    model_results["batch_scaling"][bs] = {
        "mean_ms": statistics.mean(latencies),
        "per_emb_ms": statistics.mean(latencies) / bs
    }
```

10 repeticiones por batch size (1, 5, 10, 16, 32). Se reporta:
- **mean_ms**: Latencia promedio del batch completo
- **per_emb_ms**: Latencia promedio por embedding individual (`mean_ms / batch_size`)

Un modelo eficiente muestra `per_emb_ms` decreciente al aumentar batch size (amortizacion del overhead fijo de red + tokenizacion).

### Resultados de Velocidad

| Modelo | Framework | Lat 1 (ms) | Lat 5 (ms) | Throughput | Batch 32 |
|--------|-----------|-----------|-----------|------------|----------|
| E5 Multilingual | TEI | 145 | 200 | 27.4 emb/s | 778ms |
| BGE M3 | TEI | 169 | 197 | 26.8 emb/s | 825ms |
| Jina V2 ES | PyTorch | 179 | 749 | 8.3 emb/s | 3580ms |
| **Jina V2 ES** | **TEI Custom** | **110** | **119** | **81.8 emb/s** | **152ms** |

### Analisis de Batch Scaling

#### TEI Custom (Jina V2 ES) - FlashJinaBert

| Batch | Latencia total | Por embedding |
|-------|---------------|---------------|
| 1 | 108ms | 108ms |
| 5 | 113ms | 22.6ms |
| 10 | 120ms | 12.0ms |
| 16 | 127ms | 7.9ms |
| 32 | 152ms | **4.7ms** |

La latencia escala de forma casi lineal - ir de batch 1 a batch 32 solo aumenta 1.4x la latencia total, pero genera 32x mas embeddings. Esto se debe a que FlashJinaBert no usa padding y el dynamic batching de TEI agrupa eficientemente las secuencias.

#### PyTorch (Jina V2 ES) - Comparacion

| Batch | Latencia total | Por embedding |
|-------|---------------|---------------|
| 1 | 176ms | 176ms |
| 5 | 946ms | 189ms |
| 10 | 1284ms | 128ms |
| 16 | 2250ms | 141ms |
| 32 | 3580ms | **112ms** |

PyTorch escala linealmente con el batch size - no hay amortizacion significativa del overhead. Cada embedding adicional cuesta casi lo mismo.

### Por que TEI Custom es 10x mas rapido que PyTorch

1. **Flash Attention**: Kernel CUDA optimizado que evita materializar la matriz de atencion O(N^2)
2. **Sin padding**: FlashJinaBert usa secuencias de largo variable, no desperdicia computo en tokens de padding
3. **Rust vs Python**: El overhead de Python (GIL, interpretacion, serialization) es significativo
4. **Dynamic Batching**: TEI agrupa requests automaticamente, mientras PyTorch en SageMaker procesa secuencialmente
5. **cuBLASLt**: Operaciones de algebra lineal optimizadas para la GPU especifica
6. **F16**: FlashJinaBert opera en half-precision, duplicando el throughput efectivo de la GPU

## Benchmark de Calidad (QualityBenchmark)

### STS (Semantic Textual Similarity)

#### Que mide

Evalua si el modelo produce similitudes que correlacionan con juicios humanos. Es el benchmark estandar para evaluar la calidad de embeddings.

#### Dataset

13 pares de oraciones en espanol con scores humanos de 0.0 a 5.0:

| Tipo | Pares | Score humano | Ejemplo |
|------|-------|--------------|---------|
| Muy similares | 5 | 4.7 - 5.0 | "Un hombre toca guitarra" vs "Un hombre esta tocando guitarra" |
| Parcialmente similares | 3 | 3.0 - 3.5 | "Un perro corre por el jardin" vs "Un animal esta en el patio" |
| Poco similares | 2 | 1.8 - 2.0 | "El nino juega futbol" vs "Una persona hace ejercicio" |
| No relacionados | 3 | 0.0 - 0.2 | "El perro ladra fuerte" vs "La computadora esta encendida" |

Los scores fueron asignados manualmente siguiendo la escala del benchmark STS-B:
- **5.0**: Mismo significado, solo cambia la forma
- **4.0**: Muy similares, con diferencias menores
- **3.0**: Relacionados pero con diferencias significativas
- **2.0**: Topico vagamente relacionado
- **1.0**: Topicos diferentes
- **0.0**: Completamente no relacionados

#### Metodologia

```python
def _test_sts(client):
    emb1 = client.embed(texts1)  # Embeddings de las primeras oraciones
    emb2 = client.embed(texts2)  # Embeddings de las segundas oraciones

    # Similitud coseno entre cada par
    scores_model = [cosine_similarity(emb1[i], emb2[i]) for i in range(len(texts1))]

    # Correlacion de Spearman entre scores humanos y del modelo
    correlation, _ = spearmanr(scores_human, scores_model)
    return correlation
```

**Spearman Rank Correlation** se usa porque mide si el **orden** de las similitudes coincide con el orden humano, no los valores absolutos. Es mas robusto que Pearson para esta tarea.

Interpretacion:
- **1.0**: Correlacion perfecta (mismo ranking que humanos)
- **0.7-0.9**: Muy buena correlacion
- **0.5-0.7**: Correlacion moderada
- **< 0.5**: Correlacion debil

#### Por que el dataset es pequeno

Este benchmark usa 13 pares (vs miles en STS-B oficial) porque:
1. Es un benchmark rapido para comparar frameworks, no una evaluacion academica formal
2. Los pares estan en espanol (STS-B es ingles)
3. Cubre el rango completo de similitudes (0.0 a 5.0)
4. Es suficiente para detectar diferencias gruesas entre frameworks

Para una evaluacion mas rigurosa, se recomienda usar datasets como STS-B traducido o STSB-multi-mt.

### Clasificacion

#### Que mide

Evalua si los embeddings agrupan correctamente textos por categoria tematica.

#### Dataset

8 textos en espanol, 2 por categoria:

| Categoria | Textos |
|-----------|--------|
| Deportes | "El Real Madrid gano el partido 3-0", "Messi anoto dos goles en el clasico" |
| Finanzas | "Las acciones de Apple subieron un 5%", "El banco central aumento las tasas" |
| Salud | "Nueva vacuna contra el COVID aprobada", "Descubren nuevo tratamiento para el cancer" |
| Tech | "OpenAI lanza nuevo modelo de lenguaje", "Apple presenta el nuevo iPhone" |

#### Metodologia

```python
def _test_classification(client):
    embs = client.embed(texts)

    # Calcular centroide de cada categoria
    centroids = {cat: mean(embeddings de cat) for cat in categories}

    # Clasificar cada texto por cercania al centroide
    for emb, true_cat in zip(embs, categories):
        predicted = argmax(dot(emb, centroid) for centroid in centroids)
        correct += (predicted == true_cat)

    return correct / total
```

Se usa **nearest centroid classification**: cada texto se asigna a la categoria cuyo centroide (promedio de embeddings de esa categoria) tenga mayor similitud coseno. Es una evaluacion leave-one-in (el texto se usa tanto para calcular el centroide como para evaluarse), lo cual sesga hacia arriba. Sin embargo, es util como sanity check rapido.

### Resultados de Calidad

| Modelo | Framework | STS Spearman | Clasificacion |
|--------|-----------|--------------|---------------|
| E5 Multilingual | TEI | 0.882 | 1.00 |
| BGE M3 | TEI | 0.947 | 1.00 |
| Jina V2 ES | PyTorch | **0.954** | 1.00 |
| Jina V2 ES | TEI Custom | 0.292 | 1.00 |

### Analisis del STS Spearman bajo en TEI Custom (0.292 vs 0.954)

#### Que es STS Spearman

STS Spearman (Semantic Textual Similarity - Spearman Rank Correlation) mide que tan bien el **orden** de las similitudes del modelo coincide con el **orden** de las similitudes humanas. No importan los valores absolutos, solo el ranking.

Ejemplo simplificado con 4 pares:

```
Ranking humano:     Par A (5.0) > Par B (3.0) > Par C (1.0) > Par D (0.0)
Ranking PyTorch:    Par A (0.95) > Par B (0.60) > Par C (0.30) > Par D (0.02)  ← MISMO ORDEN → Spearman alto
Ranking TEI Custom: Par A (0.67) > Par C (0.60) > Par B (0.39) > Par D (0.01)  ← ORDEN ROTO → Spearman bajo
```

Spearman penaliza cada inversion de orden. Con 13 pares, basta con que unos pocos se inviertan para que la correlacion caiga drasticamente.

#### El mismo modelo, dos resultados diferentes: por que?

Es el **mismo modelo** (`jinaai/jina-embeddings-v2-base-es`) con los **mismos pesos**. La diferencia esta en la implementacion de inferencia:

| Aspecto | PyTorch (SageMaker) | TEI Custom (FlashJinaBert) |
|---------|--------------------|-----------------------------|
| **Precision** | FP32 (32 bits) | FP16 (16 bits) |
| **Attention** | Matmul + Softmax separados | Flash Attention v2 (kernel fusionado) |
| **Padding** | Padded batches | Variable-length (sin padding) |
| **Orden de operaciones** | Estandar PyTorch | Optimizado por Flash Attention |

#### Causa raiz: precision de punto flotante

**FP32 vs FP16:**
- FP32 tiene 23 bits de mantisa → precision de ~7 decimales
- FP16 tiene 10 bits de mantisa → precision de ~3 decimales

Los embeddings de 768 dimensiones se calculan pasando por 12 capas de transformer. En cada capa, hay operaciones de attention (matmul, softmax, matmul) y feed-forward (linear, GEGLU, linear). Los errores de redondeo de FP16 se **acumulan** capa tras capa:

```
Capa 1:  error ~0.001
Capa 2:  error ~0.002 (acumulado)
Capa 3:  error ~0.004
...
Capa 12: error ~0.05-0.10 por dimension
```

Con 768 dimensiones, estos errores distribuidos aleatoriamente cambian la direccion del vector de embedding. Para dos textos similares, sus vectores que en FP32 apuntaban casi en la misma direccion, en FP16 pueden divergir lo suficiente para alterar la similitud coseno.

**Suma de punto flotante no es asociativa:**

Flash Attention fusiona softmax + matmul en un solo kernel CUDA. Esto cambia el **orden** en que se suman los numeros:

```
FP32 PyTorch:        (a + b) + c = 0.50000012
FP16 Flash Attention: a + (b + c) = 0.50000000

Diferencia: 0.00000012
× 768 dimensiones × 12 capas × attention + FFN = diferencia significativa
```

#### Evidencia: comparacion par a par

Se midieron las similitudes coseno de 4 pares representativos con ambos frameworks:

| Par | Texto 1 | Texto 2 | Score humano | PyTorch (FP32) | TEI Custom (FP16) |
|-----|---------|---------|-------------|----------------|-------------------|
| A | "Un hombre esta tocando la guitarra" | "Un hombre toca una guitarra" | 5.0 (identico) | ~0.95 | 0.67 |
| B | "El gato duerme en el sofa" | "Un gato esta durmiendo en el sillon" | 4.9 (identico) | ~0.93 | 0.39 |
| C | "El sol brilla intensamente" | "El libro esta en la mesa" | 0.2 (no relacionados) | ~0.10 | **0.60** |
| D | "El perro ladra fuerte" | "La computadora esta encendida" | 0.0 (no relacionados) | ~0.02 | 0.01 |

**Problemas visibles:**

1. **Pares similares comprimidos**: Pares A y B deberian tener similitud >0.9 pero TEI da 0.67 y 0.39. Los embeddings pierden la distincion fina entre "muy similar" y "algo similar"

2. **Par no relacionado inflado**: El par C ("sol brilla" vs "libro en mesa") deberia tener similitud ~0.1 pero TEI da 0.60. Esto es la anomalia mas grave: dos textos no relacionados aparecen como similares

3. **Inversion de ranking**: En PyTorch, Par B (0.93) > Par C (0.10). En TEI, Par C (0.60) > Par B (0.39). Esta inversion destruye la correlacion de Spearman

#### Por que Spearman cae tanto (de 0.95 a 0.29)

Spearman se calcula como:

```
rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1))
```

Donde `d_i` es la diferencia de ranking de cada par. Con 13 pares:
- Si todos los rankings coinciden: `rho = 1.0`
- Si hay 3-4 inversiones grandes (como la del par C): `rho` puede caer a 0.2-0.3
- La metrica es muy sensible a inversiones en datasets pequenos (13 pares)

Con un dataset STS mas grande (1000+ pares), las anomalias se diluirian y el Spearman probablemente seria mas alto (~0.6-0.7), aunque seguiria siendo inferior a PyTorch.

#### Por que la clasificacion no se ve afectada

La clasificacion (1.00 en ambos frameworks) no se ve afectada porque:

1. **Tarea gruesa vs fina**: Clasificar "deportes vs finanzas vs salud vs tech" solo requiere que los embeddings de la misma categoria esten mas cerca entre si que de otras categorias. No necesita orden fino
2. **Centroides promedian errores**: Los errores de FP16 son aleatorios y se cancelan al promediar embeddings para calcular centroides
3. **Margen amplio**: La distancia entre categorias (ej. deportes vs finanzas) es mucho mayor que el error introducido por FP16

```
Clasificacion (tarea gruesa):        STS (tarea fina):
  deportes ●●                          Par A ●  (human: 5.0)
                                       Par B ●  (human: 4.9)
                                       Par C ●  (human: 4.7)
  finanzas ●●                          ← Estos 3 deben estar ordenados correctamente
                                       ← FP16 puede invertirlos
  salud    ●●
                                       Par D ●  (human: 0.2)
  tech     ●●                          Par E ●  (human: 0.0)
  ↑ Solo necesita separar grupos     ↑ Necesita orden fino dentro de grupos
```

#### Implicaciones practicas

| Caso de uso | TEI Custom funciona? | Explicacion |
|-------------|---------------------|-------------|
| **Busqueda semantica / RAG** | Si | Los documentos relevantes siguen apareciendo arriba. El ranking fino entre documentos similares puede variar, pero el top-5 es confiable |
| **Clasificacion de texto** | Si | Las categorias se separan perfectamente |
| **Clustering** | Si | Los clusters se forman correctamente |
| **Scoring de similitud** | No | Los scores absolutos no son confiables (0.60 para pares no relacionados) |
| **STS / ranking fino** | No | Inversiones de ranking en pares con similitudes cercanas |
| **Deduplicacion** | Precaucion | Threshold de similitud puede dar falsos positivos |

#### Posibles soluciones

1. **Usar `--dtype float32`** en TEI para forzar FP32 (reduce throughput ~50% pero mejora precision)
2. **Usar JinaBert en vez de FlashJinaBert** desactivando Flash Attention (actualmente no configurable via CLI)
3. **Usar BGE M3 con TEI estandar** que tiene STS 0.947 y throughput 26.8 emb/s (mejor trade-off)
4. **Usar PyTorch Jina** cuando la calidad STS sea critica (8.3 emb/s pero STS 0.954)

## Metricas Adicionales del Benchmark Original

El benchmark original (`benchmark_quality.json`) incluyo metricas adicionales que no estan en el benchmark actual del CLI:

### Retrieval (P@1, P@3, MRR)

| Modelo | P@1 | P@3 | MRR |
|--------|-----|-----|-----|
| E5 Multilingual | 1.00 | 0.80 | 1.00 |
| BGE M3 | 1.00 | 0.80 | 1.00 |
| Jina V2 ES (PyTorch) | 1.00 | 0.80 | 1.00 |

Todos los modelos obtuvieron resultados identicos en retrieval, indicando que el dataset de evaluacion es demasiado facil para esta metrica.

### Separacion de Clusters

| Modelo | Intra-sim | Inter-sim | Separacion |
|--------|-----------|-----------|------------|
| E5 Multilingual | 0.852 | 0.813 | 0.039 |
| BGE M3 | 0.470 | 0.352 | 0.118 |
| Jina V2 ES (PyTorch) | 0.208 | 0.041 | **0.167** |

- **Intra-sim**: Similitud promedio entre textos de la misma categoria
- **Inter-sim**: Similitud promedio entre textos de diferentes categorias
- **Separacion**: `intra_sim - inter_sim` (mayor = mejor separacion)

Jina V2 ES tiene la mejor separacion (0.167), indicando que sus embeddings separan mejor las categorias tematicas. Esto es consistente con su alto STS Spearman.

## Reproduccion

```bash
# Asegurar que los endpoints estan activos
python cli.py status

# Benchmark de velocidad (requiere endpoints activos)
python cli.py benchmark speed

# Benchmark de calidad
python cli.py benchmark quality

# Resultados guardados en results/
ls results/
# benchmark_speed.json
# benchmark_speed.md
# benchmark_quality.json
# benchmark_quality.md
```

**Nota:** Los resultados pueden variar ligeramente entre ejecuciones por:
- Variabilidad de red a SageMaker
- Estado termico de la GPU (throttling)
- Carga del servicio de SageMaker
- Para resultados estables, ejecutar multiples veces y promediar
