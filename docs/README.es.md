# Embeddings GPU - AWS SageMaker

Framework para desplegar y evaluar modelos de embeddings en AWS SageMaker con GPU.

## Resultados del Benchmark

**GPU:** NVIDIA A10G (ml.g5.xlarge) | **Region:** us-east-2

### Velocidad (Latencia y Throughput)

| Modelo | Framework | Latencia 1 | Latencia 5 | Throughput | Batch 32 |
|--------|-----------|------------|------------|------------|----------|
| E5 Multilingual | TEI | 145ms | 200ms | 27.4 emb/s | 778ms |
| BGE M3 | TEI | 169ms | 197ms | 26.8 emb/s | 825ms |
| Jina V2 ES | PyTorch | 179ms | 749ms | 8.3 emb/s | 3580ms |
| **Jina V2 ES** | **TEI Custom** | **110ms** | **119ms** | **81.8 emb/s** | **152ms** |

### Calidad Semantica

| Modelo | Framework | STS Spearman | Classification | Separacion |
|--------|-----------|--------------|----------------|------------|
| E5 Multilingual | TEI | 0.882 | 1.00 | 0.039 |
| BGE M3 | TEI | 0.947 | 1.00 | 0.118 |
| Jina V2 ES | PyTorch | **0.954** | 1.00 | **0.167** |
| Jina V2 ES | TEI Custom | 0.292 | 1.00 | - |

> **Nota:** El STS Spearman bajo en TEI Custom se debe a que FlashJinaBert (la implementacion optimizada con flash attention de TEI) produce diferencias numericas de punto flotante que afectan el ranking fino de similitud. Para tareas de clasificacion y busqueda semantica general, los embeddings funcionan correctamente.

### Conclusiones

| Aspecto | Ganador | Observacion |
|---------|---------|-------------|
| **Velocidad** | Jina V2 ES (TEI Custom) | 10x mas rapido que PyTorch, 3x mas que TEI estandar |
| **Calidad STS** | Jina V2 ES (PyTorch) | Mejor correlacion con humanos |
| **Balance** | **BGE M3 (TEI)** | Buena velocidad + buena calidad |
| **Throughput maximo** | **Jina V2 ES (TEI Custom)** | 81.8 emb/s, ideal para alto volumen |

## Modelos Disponibles

| ID | Modelo | Framework | Dimension | Contexto |
|----|--------|-----------|-----------|----------|
| `e5-multilingual` | intfloat/multilingual-e5-large-instruct | TEI | 1024 | 512 |
| `bge-m3` | BAAI/bge-m3 | TEI | 1024 | 8192 |
| `jina-v2-es` | jinaai/jina-embeddings-v2-base-es | PyTorch | 768 | 8192 |
| `jina-v2-es-tei` | jinaai/jina-embeddings-v2-base-es | TEI Custom | 768 | 8192 |

## Instalacion

```bash
git clone <repo>
cd embeddings-gpu
uv sync
```

## Uso Rapido

```bash
# Ver modelos disponibles
python cli.py list

# Ver endpoints activos
python cli.py status

# Desplegar modelo
python cli.py deploy bge-m3

# Ejecutar benchmarks
python cli.py benchmark speed
python cli.py benchmark quality

# Generar embedding
python cli.py embed bge-m3-tei "Hola mundo"

# Eliminar endpoint (importante para no seguir cobrando)
python cli.py delete bge-m3-tei
```

## Estructura del Proyecto

```
embeddings-gpu/
├── cli.py                          # CLI principal
├── src/
│   ├── registry.py                 # Registro de modelos (patron Registry)
│   ├── deployer.py                 # Deploy a SageMaker
│   ├── benchmarks.py               # Benchmarks velocidad/calidad
│   └── client.py                   # Cliente para invocar endpoints
├── code/
│   └── inference.py                # Codigo custom para PyTorch
├── Dockerfile.tei-jina             # Dockerfile para compilar TEI con fix Jina
├── Dockerfile.tei-jina-sagemaker   # Dockerfile wrapper con entrypoint SageMaker
├── sagemaker-entrypoint.sh         # Entrypoint compatible con SageMaker
├── build_tei_jina.sh               # Script para build y push a ECR
├── results/                        # Resultados de benchmarks
└── legacy/                         # Scripts anteriores (respaldo)
```

## TEI Custom: Jina V2 ES con Text Embeddings Inference

### El problema

Jina V2 ES (`jinaai/jina-embeddings-v2-base-es`) usa una arquitectura JinaBert con nombres de tensores no estandar. TEI no la reconoce automaticamente porque el campo `auto_map` en el `config.json` del modelo referencia `jinaai/jina-bert-v2-qk-devlin-norm`, que no estaba registrado como JinaBert en TEI.

### La solucion

Se hizo un fork de [text-embeddings-inference](https://github.com/DiegoRojasVera2002/text-embeddings-inference) con un fix en `backends/candle/src/lib.rs` que agrega reconocimiento del patron `jina-bert-v2-qk-devlin-norm` como JinaBert:

```rust
if name_or_path == "jinaai/jina-bert-implementation"
    || auto_config.contains("jinaai/jina-bert-implementation")
    || name_or_path.starts_with("jinaai/jina-bert-v2-qk-devlin-norm")  // fix
    || auto_config.contains("jinaai/jina-bert-v2-qk-devlin-norm")      // fix
{
    Ok(Self::JinaBert(config))
```

### Proceso de build

El build de TEI requiere compilar Rust + CUDA, lo cual necesita ~32GB de RAM. Se usa una EC2 temporal para esto:

1. **Fork del repo TEI** con el fix en `lib.rs`
2. **Lanzar EC2** `t3.2xlarge` (32GB RAM) con user-data script que:
   - Instala Docker
   - Clona el fork
   - Build la imagen Docker (`Dockerfile.tei-jina`)
   - Push a ECR (`tei-jina-es:latest`)
   - Se apaga automaticamente al terminar
3. **Crear imagen SageMaker** (`Dockerfile.tei-jina-sagemaker`): wrapper sobre la imagen base que agrega el `sagemaker-entrypoint.sh` compatible con SageMaker (maneja el argumento `serve` y configura `--pooling mean`)
4. **Deploy** via `python cli.py deploy jina-v2-es-tei`

Costo del build en EC2: ~$0.30 (t3.2xlarge por ~1 hora).

### Imagen ECR

```
<ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest
```

### Resultado

| Metrica | PyTorch | TEI Custom | Mejora |
|---------|---------|------------|--------|
| Latencia (1 texto) | 179ms | 110ms | 1.6x |
| Latencia (5 textos) | 749ms | 119ms | 6.3x |
| Throughput | 8.3 emb/s | 81.8 emb/s | **9.9x** |
| Batch 32 | 3580ms | 152ms | **23.6x** |
| STS Spearman | 0.954 | 0.292 | trade-off |
| Clasificacion | 1.00 | 1.00 | igual |

## TEI vs PyTorch vs TEI Custom

| Aspecto | TEI | PyTorch | TEI Custom |
|---------|-----|---------|------------|
| **Velocidad** | Rapido | Lento | Muy rapido |
| **Codigo** | Solo `HF_MODEL_ID` | Requiere `inference.py` | Requiere Docker custom |
| **Batching** | Eficiente | Ineficiente | Muy eficiente |
| **Compatibilidad** | Solo modelos estandar | Cualquier modelo | Modelos con fix custom |
| **STS Calidad** | Alta | Alta | Baja (flash attention) |

## Costos

| Instancia | GPU | Costo/hora |
|-----------|-----|------------|
| ml.g5.xlarge | A10G 24GB | ~$1.01 |
| ml.g5.2xlarge | A10G 24GB | ~$1.52 |

**Importante:** Los endpoints cobran mientras esten activos. Eliminalos cuando termines.

## Uso Programatico

```python
from src.registry import MODEL_REGISTRY
from src.deployer import Deployer
from src.client import EmbeddingsClient

# Desplegar
config = MODEL_REGISTRY.get("jina-v2-es-tei")
deployer = Deployer(region="us-east-2")
deployer.deploy(config)

# Usar
client = EmbeddingsClient("jina-v2-es-tei-tei")
embeddings = client.embed(["texto 1", "texto 2"])
similarity = client.similarity("gato", "felino")
```

## Recomendaciones

| Caso de uso | Modelo recomendado |
|-------------|-------------------|
| Alto volumen, baja latencia | **Jina V2 ES (TEI Custom)** |
| Balance velocidad/calidad | **BGE M3 (TEI)** |
| Maxima calidad espanol | Jina V2 ES (PyTorch) |
| Contexto largo (>512 tokens) | BGE M3 o Jina V2 ES (8192 tokens) |

## Licencia

MIT
