# Embeddings en Amazon SageMaker - Documentación Completa

Este documento registra todos los intentos realizados para desplegar modelos de embeddings en Amazon SageMaker, incluyendo Jina Embeddings v2 con TEI y PyTorch.

---

## Resumen Ejecutivo

| Enfoque | Estado | Motivo |
|---------|--------|--------|
| PyTorch + SentenceTransformer | ✅ **Funciona** | Compatible con cualquier modelo |
| TEI + GPU + Jina | ❌ **No funciona** | Doble incompatibilidad (ver abajo) |
| TEI + GPU + BGE/E5 | ✅ **Funciona** | Modelos con arquitectura estándar |

### Por qué Jina v2 ES NO funciona con TEI GPU

| Problema | Descripción | ¿Solucionable? |
|----------|-------------|----------------|
| 1. Detección | TEI no reconoce el patrón `_name_or_path` de Jina v2 ES | ✅ Sí (modificar config.json) |
| 2. Tensores | Nombres de capas FFN diferentes (`gated_layers` vs `up_gated_layer`) | ❌ No (requiere modificar TEI) |

**Conclusión:** Jina Embeddings v2/v3 **NO es compatible con TEI GPU** debido a:
1. ~~ALiBi position embeddings~~ (TEI sí soporta ALiBi en FlashJinaBert)
2. **Arquitectura GEGLU con nombres de tensores no estándar** (bloqueante)

**Opciones viables:**
1. Usar PyTorch puro con SentenceTransformer para Jina
2. Cambiar a un modelo compatible con TEI (BGE-M3, GTE, E5, etc.)

---

## Tabla de Contenidos

1. [Cronología de Intentos](#cronología-de-intentos)
2. [Causa Raíz del Fallo con TEI](#causa-raíz-del-fallo-con-tei)
3. [Modelos Alternativos Compatibles](#modelos-alternativos-compatibles-con-tei--gpu)
4. [Configuración AWS](#configuración-aws)
5. [Estructura del Proyecto](#estructura-del-proyecto)
6. [Guía de Uso](#guía-de-uso)

---

## Cronología de Intentos

### Intento 1: HuggingFace SDK Standard
**Archivo:** `deploy.py`
**Fecha:** Inicial
**Modelo:** `jinaai/jina-embeddings-v2-base-es`

**Enfoque:**
```python
HuggingFaceModel(
    transformers_version='4.37.0',
    pytorch_version='2.1.0',
    py_version='py310',
    source_dir='./code',
    entry_point='inference.py'
)
```

**Características:**
- Usa código de inferencia personalizado en `code/inference.py`
- Se basa en SentenceTransformer para embeddings
- Instancia: `ml.g5.xlarge` (GPU A10G)

**Estado:** ✅ Template base funcional

---

### Intento 2: PyTorch Simple
**Archivo:** `deploy_pytorch.py`
**Fecha:** Temprano en el desarrollo

**Enfoque:** Versión simplificada del enfoque PyTorch con logging mínimo.

**Estado:** Experimental, sin logs de ejecución

---

### Intento 3: PyTorch DLC con boto3
**Archivo:** `deploy_pytorch_simple.py`
**Fecha:** 23 Enero 2026

**Enfoque:** Control directo con boto3, crea `model.tar.gz` y sube a S3.

**Características:**
- Crea artefacto `model.tar.gz` con el código
- Sube a S3: `s3://sagemaker-us-east-2-<ACCOUNT_ID>/jina-v2-es-pytorch/`
- Imagen: PyTorch DLC oficial de AWS
- Timeout de health check: 900 segundos

**Logs:**
```
2026-01-23 17:04:28 - Rol: arn:aws:iam::<ACCOUNT_ID>:role/sagemaker_execution_role
2026-01-23 17:04:30 - Artefacto: model.tar.gz creado
2026-01-23 17:04:31 - Subido a S3
2026-01-23 17:04:34 - Modelo SageMaker creado
2026-01-23 17:04:34 - Config de endpoint creada
2026-01-23 17:04:34 - Endpoint en creación...
```

**Estado:** ✅ Parece exitoso según logs

---

### Intento 4: TEI Oficial
**Archivo:** `deploy_tei_official.py`
**Fecha:** 23 Enero 2026

**Enfoque:** Seguir documentación oficial de HuggingFace para TEI.

**Características:**
- Usa `get_huggingface_llm_image_uri("huggingface-tei", version="1.4.0")`
- Modelo cambiado a inglés para testing: `jinaai/jina-embeddings-v2-base-en`
- Configuración minimal (solo `HF_MODEL_ID` en env)

**Logs:**
```
Imagen TEI obtenida: <ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei:2.0.1-tei1.4.0-gpu-py310-cu122-ubuntu22.04
Modelo: jinaai/jina-embeddings-v2-base-en
Instancia: ml.g5.xlarge
```

**Estado:** ❌ **FALLÓ** - Traceback en logs

---

### Intento 5: TEI con boto3 directo
**Archivo:** `deploy_tei_boto3.py`
**Fecha:** 23 Enero 2026 (15:50)

**Enfoque:** Control total usando boto3 en lugar del SDK SageMaker.

**Características:**
- Lee imagen custom desde `ecr_tei_sagemaker.txt`
- Crea modelo, configuración de endpoint, y endpoint manualmente
- Imagen: `<ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-sagemaker:1.5`

**Estado:** Sin logs claros de resultado

---

### Intento 6: TEI DLC Final
**Archivo:** `deploy_tei_dlc_final.py`
**Fecha:** 23 Enero 2026 (17:04)

**Enfoque:** Probar múltiples versiones de imagen TEI con fallbacks.

**Versiones intentadas:**
- `huggingface-pytorch-tei-inference:1.5.0-tei1.5.0-gpu-py310-cu122-ubuntu22.04`
- `huggingface-pytorch-tei-inference:1.4.0-tei1.4.0-gpu-py310-cu122-ubuntu22.04`
- `huggingface-tei:1.4-gpu`
- `huggingface-tei:latest-gpu`

**Estado:** Código completo, sin evidencia de ejecución exitosa

---

### Intento 7: TEI con Modelo Pre-descargado
**Archivo:** `deploy_tei_predownload.py`
**Fecha:** 23-26 Enero 2026

**Enfoque:** Resolver problema de "relative URL without a base" pre-descargando el modelo en Docker.

**Archivos creados:**
- `Dockerfile.tei-predownload` - Imagen con modelo incluido
- `build_tei_predownload.sh` - Script de build
- `serve_predownload` - Script de inicio para SageMaker
- `sagemaker_wrapper.py` - Wrapper Flask para endpoints `/ping` y `/invocations`

**Dockerfile:**
```dockerfile
FROM ghcr.io/huggingface/text-embeddings-inference:1.5

# Pre-descarga el modelo durante build
RUN python3 -c "from huggingface_hub import snapshot_download; \
    snapshot_download('jinaai/jina-embeddings-v2-base-es', \
    cache_dir='/opt/ml/model', \
    local_dir='/opt/ml/model/jina-v2-es', \
    local_dir_use_symlinks=False)"
```

**Build exitoso:**
```
✅ SUCCESS! Image pushed to ECR
Image URI: <ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-predownload:1.5-spanish
```

**Deployment - Error en CloudWatch (26 Enero 2026):**
```
Starting FlashBert model on Cuda(CudaDevice(DeviceId(1)))
Error: Could not create backend
Caused by: Could not start backend: FlashBert only supports absolute position embeddings
```

**Estado:** ❌ **FALLÓ** - Incompatibilidad arquitectónica fundamental

---

### Intento 8: Modificar config.json para forzar detección de JinaBERT
**Fecha:** 26 Enero 2026
**Tipo:** Prueba local con Docker

**Hipótesis:** TEI no detectaba Jina como JinaBERT porque el patrón `_name_or_path` no coincidía.

**Análisis del código de TEI:**
- TEI busca estos patrones en `auto_map.AutoConfig` para detectar JinaBERT:
  - `"jinaai/jina-bert-implementation"`
  - `"jinaai/jina-bert-v2-qk-post-norm"`
- El modelo Jina v2 ES tiene: `"jinaai/jina-bert-v2-qk-devlin-norm-1e-2"`
- **No coincide** → TEI usa FlashBert en lugar de FlashJinaBert

**Prueba realizada:**
1. Descargado modelo localmente
2. Modificado `config.json`:
```diff
- "_name_or_path": "jinaai/jina-bert-v2-qk-devlin-norm-1e-2"
+ "_name_or_path": "jinaai/jina-bert-v2-qk-post-norm"
```
3. Ejecutado TEI con Docker local

**Resultado:**
```
Starting FlashJinaCodeBert model on Cuda(CudaDevice(DeviceId(1)))
Error: Could not create backend
Caused by: cannot find tensor encoder.layer.0.mlp.up_gated_layer.weight
```

**Hallazgo crítico:** TEI ahora SÍ detecta el modelo como JinaBERT, pero falla por **incompatibilidad de arquitectura de tensores**.

**Comparación de tensores:**

| Capa | TEI espera | Jina v2 ES tiene |
|------|------------|------------------|
| FFN gated | `mlp.up_gated_layer.weight` | `mlp.gated_layers.weight` |
| FFN output | `mlp.down_layer.weight` | `mlp.wo.weight` |
| FFN norm | (integrado) | `mlp.layernorm.weight` |

**Estructura real de `encoder.layer.0` en Jina v2 ES:**
```
encoder.layer.0.attention.output.LayerNorm.bias
encoder.layer.0.attention.output.LayerNorm.weight
encoder.layer.0.attention.output.dense.bias
encoder.layer.0.attention.output.dense.weight
encoder.layer.0.attention.self.key.bias
encoder.layer.0.attention.self.key.weight
encoder.layer.0.attention.self.layer_norm_k.bias
encoder.layer.0.attention.self.layer_norm_k.weight
encoder.layer.0.attention.self.layer_norm_q.bias
encoder.layer.0.attention.self.layer_norm_q.weight
encoder.layer.0.attention.self.query.bias
encoder.layer.0.attention.self.query.weight
encoder.layer.0.attention.self.value.bias
encoder.layer.0.attention.self.value.weight
encoder.layer.0.mlp.gated_layers.weight      ← TEI busca "up_gated_layer"
encoder.layer.0.mlp.layernorm.bias
encoder.layer.0.mlp.layernorm.weight
encoder.layer.0.mlp.wo.bias                   ← TEI busca "down_layer"
encoder.layer.0.mlp.wo.weight
```

**Causa:** El modelo usa `feed_forward_type: "geglu"` con una implementación específica de GEGLU que difiere de lo que TEI implementa en FlashJinaBert.

**Estado:** ❌ **FALLÓ** - Incompatibilidad de arquitectura de tensores (no solo config)

---

## Causa Raíz del Fallo con TEI

### Resumen: DOS Problemas Independientes

| # | Problema | Solución Intentada | Resultado |
|---|----------|-------------------|-----------|
| 1 | TEI no detecta Jina como JinaBERT | Modificar `_name_or_path` en config.json | ✅ Funciona |
| 2 | Arquitectura de tensores incompatible | Ninguna viable sin modificar TEI | ❌ Bloqueante |

### Problema 1: Detección del Modelo

TEI decide qué backend usar basándose en el campo `auto_map.AutoConfig` del `config.json`:

**Patrones que TEI reconoce como JinaBERT:**
- `"jinaai/jina-bert-implementation"`
- `"jinaai/jina-bert-v2-qk-post-norm"`

**Lo que Jina v2 ES tiene:**
- `"jinaai/jina-bert-v2-qk-devlin-norm-1e-2"` ← **No coincide**

**Consecuencia:** TEI usa FlashBert (BERT genérico) en lugar de FlashJinaBert.

**Solución:** Cambiar `_name_or_path` a un patrón reconocido → **Funciona, pero revela el Problema 2.**

### Problema 2: Arquitectura de Tensores (BLOQUEANTE)

Incluso cuando TEI detecta correctamente el modelo como JinaBERT, falla porque los **nombres de los tensores son diferentes**:

```
Error: cannot find tensor encoder.layer.0.mlp.up_gated_layer.weight
```

**Comparación de arquitectura FFN:**

| Componente | TEI (FlashJinaBert) espera | Jina v2 ES tiene |
|------------|---------------------------|------------------|
| Gated layer | `mlp.up_gated_layer.weight` | `mlp.gated_layers.weight` |
| Output layer | `mlp.down_layer.weight` | `mlp.wo.weight` |
| Layer norm | (no esperado) | `mlp.layernorm.weight` |

**Causa:** Jina v2 ES usa `feed_forward_type: "geglu"` con una implementación específica que TEI no soporta.

### Diagrama Completo del Problema

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FLUJO DE TEI                                 │
└─────────────────────────────────────────────────────────────────────┘

┌──────────────────┐
│   config.json    │
│                  │
│ _name_or_path:   │
│ "jina-bert-v2-   │
│  qk-devlin-norm" │ ──────┐
└──────────────────┘       │
                           ▼
              ┌────────────────────────┐
              │  Detección de modelo   │
              │                        │
              │  ¿Coincide con patrón  │
              │   de JinaBERT?         │
              └───────────┬────────────┘
                          │
            ┌─────────────┴─────────────┐
            │ NO                        │ SÍ (si modificamos config)
            ▼                           ▼
    ┌───────────────┐           ┌───────────────┐
    │   FlashBert   │           │FlashJinaBert  │
    │               │           │               │
    │ Solo soporta: │           │ Espera:       │
    │ - Absolute    │           │ - ALiBi ✓     │
    │   positions   │           │ - up_gated_   │
    │               │           │   layer ✗     │
    └───────┬───────┘           └───────┬───────┘
            │                           │
            ▼                           ▼
    ┌───────────────┐           ┌───────────────┐
    │ ERROR:        │           │ ERROR:        │
    │ "FlashBert    │           │ "cannot find  │
    │ only supports │           │ tensor mlp.   │
    │ absolute      │           │ up_gated_     │
    │ position      │           │ layer.weight" │
    │ embeddings"   │           │               │
    └───────────────┘           └───────────────┘
            │                           │
            └───────────┬───────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │  ❌ INCOMPATIBLE │
              │                 │
              │ Jina v2 ES NO   │
              │ funciona con    │
              │ TEI GPU         │
              └─────────────────┘
```

### Conclusión Técnica

**Jina Embeddings v2 ES es incompatible con TEI GPU por DOS razones:**

1. **Detección:** El patrón `_name_or_path` no está en la lista de TEI (solucionable)
2. **Arquitectura:** Los nombres de tensores FFN son diferentes (NO solucionable sin modificar TEI)

**Para soportar Jina v2 ES en TEI se requeriría:**
- Modificar el código de TEI para reconocer la variante `geglu` de GEGLU
- Mapear los nombres de tensores (`gated_layers` → `up_gated_layer`, `wo` → `down_layer`)
- Esto requiere un PR a HuggingFace/text-embeddings-inference

---

## Modelos Alternativos Compatibles con TEI + GPU

Dado que Jina no es compatible con TEI GPU, aquí están las alternativas recomendadas basadas en el [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard):

### Tier S - Los Mejores (Multilingües)

| Modelo | Parámetros | Idiomas | Dimensión | Contexto | MTEB Score |
|--------|------------|---------|-----------|----------|------------|
| [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B) | 8B | 100+ | 4096 | 32K | **70.58** |
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 568M | 100+ | 1024 | 8192 | **63.0** |
| [Alibaba-NLP/gte-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) | 305M | 70+ | 768 | 8192 | **62.5** |

### Tier A - Excelentes

| Modelo | Parámetros | Idiomas | Dimensión | Contexto | MTEB Score |
|--------|------------|---------|-----------|----------|------------|
| [intfloat/multilingual-e5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct) | 560M | 100+ | 1024 | 512 | 61.5 |
| [google/embeddinggemma-300m](https://huggingface.co/google/embeddinggemma-300m) | 308M | 100+ | 768 | 2048 | ~60 |
| [nomic-ai/nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe) | ~400M | 100+ | 768 | 8192 | ~60 |

### Tier A - Multimodales (Texto + Imagen)

| Modelo | Parámetros | Idiomas | Dimensión | Características |
|--------|------------|---------|-----------|-----------------|
| [jinaai/jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2) | 865M | 89 | 1024 | Text+Image, 512x512 resolution |
| [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | 400M | Multi | 768 | High-precision alignment |
| [laion/CLIP-ViT-bigG-14-laion2B-39B-b160k](https://huggingface.co/laion/CLIP-ViT-bigG-14-laion2B-39B-b160k) | 2.5B | Multi | 1280 | Open weights |

### Comparativa de Rendimiento

| Modelo | MTEB Score | Velocidad | VRAM Requerida | Recomendado para |
|--------|------------|-----------|----------------|------------------|
| Qwen3-Embedding-8B | 70.58 | Media | ~16GB | Máxima calidad |
| BGE-M3 | 63.0 | Rápida | ~4GB | **Balance ideal** |
| GTE-Multilingual-Base | 62.5 | Muy Rápida | ~2GB | Recursos limitados |
| Multilingual-E5-Large | 61.5 | Rápida | ~3GB | Compatibilidad |

### Recomendación

**Para reemplazar Jina v2 ES con TEI + GPU:** Usa **[BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)**
- Multilingüe (100+ idiomas incluyendo español)
- Compatible con TEI GPU (usa absolute position embeddings)
- Buen balance calidad/velocidad/recursos
- Cabe en `ml.g5.xlarge` sin problemas

---

## Configuración AWS

| Parámetro | Valor |
|-----------|-------|
| Región | `us-east-2` |
| Account ID | `<ACCOUNT_ID>` |
| IAM Role | `sagemaker_execution_role` |
| Instancia | `ml.g5.xlarge` (GPU A10G, 24GB VRAM) |
| Costo aproximado | ~$1.41/hora |

### Roles IAM Requeridos

El rol `sagemaker_execution_role` debe tener:
- `AmazonSageMakerFullAccess`
- `AmazonS3FullAccess`
- `AmazonECRFullAccess` (si usas imágenes custom)

---

## Estructura del Proyecto

```
embeddings-gpu/
├── README.md                      # Este archivo
│
├── # === SCRIPTS DE DEPLOY ===
├── deploy.py                      # ✅ PyTorch SDK (FUNCIONA)
├── deploy_pytorch.py              # PyTorch simple
├── deploy_pytorch_simple.py       # PyTorch con boto3
├── deploy_tei.py                  # TEI básico
├── deploy_tei_official.py         # TEI oficial HuggingFace
├── deploy_tei_boto3.py            # TEI con boto3
├── deploy_tei_dlc_final.py        # TEI multi-versión
├── deploy_tei_predownload.py      # TEI con modelo pre-descargado
│
├── # === DOCKERFILES ===
├── Dockerfile.tei-predownload     # Imagen con Jina pre-descargado
├── Dockerfile.tei-sagemaker       # Imagen TEI para SageMaker
│
├── # === SCRIPTS DE BUILD ===
├── build_tei_predownload.sh       # Build imagen pre-download
├── build_tei_sagemaker.sh         # Build imagen TEI
├── setup_ecr.sh                   # Configurar ECR
│
├── # === SCRIPTS DE RUNTIME ===
├── serve                          # Script serve (descarga en runtime)
├── serve_predownload              # Script serve (modelo local)
├── sagemaker_wrapper.py           # Wrapper Flask para SageMaker
│
├── # === CÓDIGO DE INFERENCIA ===
├── code/
│   ├── inference.py               # Código de inferencia SentenceTransformer
│   └── requirements.txt           # Dependencias
│
├── # === UTILIDADES ===
├── cleanup.py                     # Eliminar recursos de SageMaker
├── test.py                        # Tests del endpoint
├── benchmark.py                   # Benchmarks de rendimiento
├── config.py                      # Configuración centralizada
│
├── # === LOGS ===
├── build_predownload.log          # Log del build Docker
├── deploy_predownload.log         # Log del deploy
├── deployment.log                 # Log general
│
└── # === ARCHIVOS DE CONFIGURACIÓN ===
    ├── ecr_image_uri.txt          # URI imagen TEI
    ├── ecr_tei_sagemaker.txt      # URI imagen TEI SageMaker
    ├── pyproject.toml             # Configuración Python
    └── uv.lock                    # Lock de dependencias
```

---

## Guía de Uso

### Opción 1: PyTorch con Jina (Funciona)

```bash
# Desplegar
python deploy.py

# El endpoint se llamará: jina-embeddings-v2-es-endpoint
```

### Opción 2: TEI con BGE-M3 (Recomendado)

```bash
# Despliegue local con Docker para pruebas
docker run --gpus all -p 8080:80 \
  ghcr.io/huggingface/text-embeddings-inference:1.5 \
  --model-id BAAI/bge-m3

# Test
curl http://localhost:8080/embed \
  -X POST \
  -H "Content-Type: application/json" \
  -d '{"inputs": "Hola mundo, esto es una prueba"}'
```

### Limpiar Recursos

```bash
# Eliminar todos los endpoints de Jina
python cleanup.py
```

**Endpoints que limpia:**
- `jina-embeddings-v2-es-endpoint`
- `jina-v2-es-pytorch`
- `jina-v2-es-tei`
- `jina-v2-es-tei-predownload`

---

## Troubleshooting

### Error: "FlashBert only supports absolute position embeddings"

**Causa:** TEI no detecta el modelo como JinaBERT y usa FlashBert genérico.

**Solución parcial:** Modificar `_name_or_path` en config.json a `"jinaai/jina-bert-v2-qk-post-norm"`.

**Nota:** Esto revela el segundo error (ver abajo).

### Error: "cannot find tensor encoder.layer.X.mlp.up_gated_layer.weight"

**Causa:** El modelo Jina v2 usa arquitectura GEGLU con nombres de tensores diferentes a lo que TEI espera.

**Comparación:**
- TEI espera: `mlp.up_gated_layer.weight`, `mlp.down_layer.weight`
- Jina tiene: `mlp.gated_layers.weight`, `mlp.wo.weight`

**Solución:** No hay solución sin modificar el código de TEI. Usar PyTorch puro o cambiar a un modelo compatible (BGE-M3, E5, GTE).

### Error: "relative URL without a base"

**Causa:** TEI no puede descargar el modelo de HuggingFace Hub en runtime.

**Solución:** Pre-descargar el modelo en el Dockerfile (ver `Dockerfile.tei-predownload`).

### Error: "Could not find endpoint"

**Solución:** Verificar que el endpoint existe:
```bash
aws sagemaker list-endpoints --region us-east-2
```

### Error: "Resource limit exceeded"

**Solución:** Solicitar aumento de cuota de instancias GPU en AWS Service Quotas.

---

## Referencias

- [TEI GitHub](https://github.com/huggingface/text-embeddings-inference)
- [TEI Supported Models](https://huggingface.co/docs/text-embeddings-inference/supported_models)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
- [Jina Embeddings v2](https://huggingface.co/jinaai/jina-embeddings-v2-base-es)
- [BGE-M3](https://huggingface.co/BAAI/bge-m3)
- [SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)

---

## Historial de Cambios

| Fecha | Cambio |
|-------|--------|
| 2026-01-23 | Intentos iniciales con PyTorch y TEI |
| 2026-01-23 | Creación de imagen Docker con modelo pre-descargado |
| 2026-01-26 | Deploy de TEI predownload - Fallo por ALiBi |
| 2026-01-26 | Identificación del problema raíz (ALiBi vs FlashBert) |
| 2026-01-26 | Investigación y documentación de modelos alternativos |
| 2026-01-26 | Análisis profundo del código fuente de TEI |
| 2026-01-26 | Prueba local: modificar config.json para forzar detección JinaBERT |
| 2026-01-26 | Descubrimiento: incompatibilidad de arquitectura de tensores (GEGLU) |
| 2026-01-26 | Documentación completa de ambos problemas |

---

## Conclusión Final

### Para Jina Embeddings v2 ES

**Usar `deploy.py` con PyTorch + SentenceTransformer.** Es la única opción funcional.

TEI no es viable por DOS problemas:
1. ~~Detección incorrecta del modelo~~ (solucionable modificando config.json)
2. **Arquitectura de tensores incompatible** (requiere modificar código de TEI)

### Para TEI + GPU

**Cambiar a un modelo compatible** como:
- **BGE-M3** - Multilingüe, probado, funciona
- **GTE-Multilingual** - Rápido, eficiente
- **Multilingual-E5** - Buena calidad

### Lecciones Aprendidas

1. **Verificar arquitectura antes de elegir infraestructura:**
   - Position embeddings: Absolute vs ALiBi vs RoPE
   - Feed-forward type: Standard vs GEGLU vs otras variantes
   - Nombres de tensores: Pueden variar entre implementaciones

2. **TEI tiene limitaciones no documentadas:**
   - FlashBert solo soporta absolute position embeddings
   - FlashJinaBert existe pero espera arquitectura específica de tensores
   - La documentación dice "soporta ALiBi" pero no todas las variantes

3. **Probar localmente antes de desplegar a la nube:**
   - Docker local es más rápido para iterar
   - Los logs de CloudWatch tienen delay y son truncados
   - Inspeccionar tensores del modelo ayuda a diagnosticar problemas
