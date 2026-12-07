# CLI de Embeddings GPU

Herramienta para desplegar y evaluar modelos de embeddings en AWS SageMaker.

## Instalación

```bash
cd embeddings-gpu
uv sync
```

## Ciclo de Vida Completo (Ejemplo)

Ejemplo paso a paso desplegando Jina V2 ES con TEI Custom, desde cero hasta eliminarlo:

```bash
# 1. Ver qué modelos hay disponibles y qué endpoint se va a crear
python cli.py list
# Salida:
#   e5-multilingual      tei        intfloat/multilingual-e5-large-instruct
#   bge-m3               tei        BAAI/bge-m3
#   jina-v2-es           pytorch    jinaai/jina-embeddings-v2-base-es
#   jina-v2-es-tei       tei-custom jinaai/jina-embeddings-v2-base-es
#
# El endpoint se llama: {id}-tei → "jina-v2-es-tei-tei"

# 2. Verificar que no hay endpoints activos (para no pagar de más)
python cli.py status
# Salida:
#   Endpoints activos:
#   ------------------------------------------------------------ (vacío)

# 3. Desplegar el modelo (~5-7 minutos)
python cli.py deploy jina-v2-es-tei
# Salida:
#   [Deploy] Jina Embeddings V2 Spanish (TEI)
#     Model: jinaai/jina-embeddings-v2-base-es
#     Framework: tei-custom
#     Instance: ml.g5.xlarge
#     Image (custom): <ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest
#   ----------------!
#     Endpoint: jina-v2-es-tei-tei

# 4. Verificar que está activo
python cli.py status
# Salida:
#   ● jina-v2-es-tei-tei                  InService

# 5. Probar con un texto
python cli.py embed jina-v2-es-tei-tei "Hola mundo, esto es una prueba"
# Salida:
#   Endpoint: jina-v2-es-tei-tei
#   Dimension: 768
#   Embedding: [0.021, -0.023, 0.015, ...]...

# 6. Probar búsqueda semántica
python cli.py search jina-v2-es-tei-tei "inteligencia artificial"
# Salida:
#   Query: inteligencia artificial
#   --------------------------------------------------
#     [0.892] El machine learning revoluciona la industria
#     [0.756] Python es un lenguaje de programación versátil
#     ...

# 7. Ejecutar benchmarks de velocidad
python cli.py benchmark speed
# Salida:
#   RESUMEN
#   Model            Lat1 (ms)  Lat5 (ms)   Throughput
#   jina-v2-es-tei      109.7      119.3         81.8

# 8. Ejecutar benchmarks de calidad
python cli.py benchmark quality
# Salida:
#   RESUMEN
#   Model              STS Spearman  Classification
#   jina-v2-es-tei           0.2916            1.00

# 9. IMPORTANTE: Eliminar el endpoint cuando termines (~$1.01/hora mientras esté activo)
python cli.py delete jina-v2-es-tei-tei

# 10. Verificar que se eliminó
python cli.py status
# Salida: (vacío)
```

> **Nota sobre nombres de endpoint:** El nombre del endpoint es `{model_id}-tei`. Para `jina-v2-es-tei`, el endpoint se llama `jina-v2-es-tei-tei`. Usa `python cli.py list` para ver los IDs y `python cli.py status` para ver los endpoints activos con su nombre exacto.

## Comandos Disponibles

### Listar modelos registrados

```bash
python cli.py list
```

Muestra todos los modelos disponibles para desplegar:

```
Modelos registrados:
------------------------------------------------------------
  e5-multilingual      tei        intfloat/multilingual-e5-large-instruct
  bge-m3               tei        BAAI/bge-m3
  jina-v2-es           pytorch    jinaai/jina-embeddings-v2-base-es
  jina-v2-es-tei       tei-custom jinaai/jina-embeddings-v2-base-es
```

### Ver endpoints activos

```bash
python cli.py status
```

Muestra los endpoints desplegados en SageMaker:

```
Endpoints activos:
------------------------------------------------------------
  ● e5-multilingual-tei              InService
  ● bge-m3-tei                       InService
  ○ jina-v2-es-pytorch               Failed
```

## Desplegar Modelos

### Desplegar modelo TEI (recomendado)

```bash
# E5 Multilingual - mejor balance velocidad/calidad
python cli.py deploy e5-multilingual

# BGE M3 - contexto largo (8192 tokens)
python cli.py deploy bge-m3
```

### Desplegar modelo PyTorch

```bash
# Jina V2 Spanish - requiere código custom
python cli.py deploy jina-v2-es
```

### Desplegar modelo TEI Custom (imagen Docker custom desde ECR)

```bash
# Jina V2 Spanish via TEI - máximo throughput (81.8 emb/s)
python cli.py deploy jina-v2-es-tei
```

### Eliminar endpoint

```bash
python cli.py delete e5-multilingual-tei
python cli.py delete bge-m3-tei
```

## Benchmarks

### Benchmark de Velocidad (Latencia y Throughput)

```bash
python cli.py benchmark speed
```

Ejecuta pruebas de rendimiento en todos los endpoints activos:

| Métrica | Descripción |
|---------|-------------|
| Latency 1 | Tiempo para procesar 1 texto (ms) |
| Latency 5 | Tiempo para procesar 5 textos (ms) |
| Latency 10 | Tiempo para procesar 10 textos (ms) |
| Throughput | Embeddings por segundo (emb/s) |
| Batch Scaling | Latencia con diferentes tamaños de batch |

**Ejemplo de resultados:**

```
RESUMEN
======================================================================
Model            Lat1 (ms)   Lat5 (ms)   Throughput
--------------------------------------------------
e5-multilingual      145.0       165.0         30.8
bge-m3               169.0       197.0         26.8
jina-v2-es           179.0       749.0          8.3
```

### Benchmark de Calidad

```bash
python cli.py benchmark quality
```

Evalúa la calidad semántica de los embeddings:

| Métrica | Descripción |
|---------|-------------|
| STS Spearman | Correlación con juicios humanos de similitud (0-1) |
| Classification Acc | Precisión en clasificación por centroide (0-1) |

**Ejemplo de resultados:**

```
RESUMEN
======================================================================
Model            STS Spearman    Classification
--------------------------------------------------
e5-multilingual         0.8818            1.00
bge-m3                  0.9012            1.00
jina-v2-es              0.9541            1.00
```

## Generar Embeddings

### Embedding simple

```bash
python cli.py embed e5-multilingual-tei "Hola mundo"
```

Salida:
```
Endpoint: e5-multilingual-tei
Dimension: 1024
Embedding: [0.0123, -0.0456, 0.0789, ...]...
```

### Búsqueda semántica

```bash
python cli.py search e5-multilingual-tei "machine learning"
```

Busca en documentos de ejemplo y retorna los más similares:
```
Query: machine learning
--------------------------------------------------
  [0.892] El machine learning revoluciona la industria
  [0.756] Python es un lenguaje de programación versátil
  [0.612] AWS ofrece servicios de cloud computing
```

## Resultados

Los benchmarks guardan resultados en la carpeta `results/`:

```
results/
├── benchmark_speed.json      # Datos crudos velocidad
├── benchmark_speed.md        # Tabla markdown velocidad
├── benchmark_quality.json    # Datos crudos calidad
└── benchmark_quality.md      # Tabla markdown calidad
```

## Costos

| Instancia | GPU | VRAM | Costo/hora |
|-----------|-----|------|------------|
| ml.g5.xlarge | A10G | 24GB | ~$1.01 |
| ml.g5.2xlarge | A10G | 24GB | ~$1.52 |

**Importante:** Los endpoints cobran mientras estén activos. Elimínalos cuando no los uses:

```bash
python cli.py delete <endpoint-name>
```

## Comparativa de Modelos

| Modelo | Framework | Throughput | STS Spearman | Recomendado para |
|--------|-----------|------------|--------------|------------------|
| E5 Multilingual | TEI | 27.4 emb/s | 0.882 | Multilingue general |
| BGE M3 | TEI | 26.8 emb/s | 0.947 | Balance velocidad/calidad |
| Jina V2 ES | PyTorch | 8.3 emb/s | 0.954 | Maxima calidad español |
| **Jina V2 ES** | **TEI Custom** | **81.8 emb/s** | 0.292 | **Maximo throughput** |

## Uso Programático

```python
from src.registry import MODEL_REGISTRY
from src.deployer import Deployer
from src.client import EmbeddingsClient
from src.benchmarks import SpeedBenchmark, QualityBenchmark

# Obtener configuración de modelo
config = MODEL_REGISTRY.get("bge-m3")

# Desplegar
deployer = Deployer(region="us-east-2")
deployer.deploy(config)

# Usar cliente
client = EmbeddingsClient("bge-m3-tei")
embeddings = client.embed(["texto 1", "texto 2"])
similarity = client.similarity("gato", "felino")
results = client.search("query", ["doc1", "doc2", "doc3"])

# Ejecutar benchmarks
speed = SpeedBenchmark()
speed.run([config])
speed.save("benchmark_speed")
```
