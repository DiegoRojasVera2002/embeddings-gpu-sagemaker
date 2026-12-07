# TEI Custom Build: Fix para Jina Embeddings V2 Base ES

## Contexto del Problema

El modelo `jinaai/jina-embeddings-v2-base-es` no es compatible de forma nativa con [Text Embeddings Inference (TEI)](https://github.com/huggingface/text-embeddings-inference) de Hugging Face. Al intentar desplegarlo, TEI falla porque no reconoce la arquitectura del modelo.

### Causa raiz

TEI determina que tipo de modelo cargar leyendo el campo `auto_map` del `config.json` del modelo en Hugging Face. Para Jina V2 Base ES, el `config.json` contiene:

```json
{
  "auto_map": {
    "AutoConfig": "jinaai/jina-bert-v2-qk-devlin-norm--configuration_bert.JinaBertConfig",
    "AutoModel": "jinaai/jina-bert-v2-qk-devlin-norm--modeling_bert.JinaBertModel"
  }
}
```

TEI usa este campo en `backends/candle/src/lib.rs` para decidir si un modelo es JinaBert, JinaCodeBert o Bert estandar. El codigo original solo reconocia dos patrones:

```rust
// Codigo original en BertConfigWrapper::deserialize()
if name_or_path == "jinaai/jina-bert-implementation"
    || auto_config.contains("jinaai/jina-bert-implementation")
{
    Ok(Self::JinaBert(config))  // Reconocido como JinaBert
} else if name_or_path == "jinaai/jina-bert-v2-qk-post-norm"
    || auto_config.contains("jinaai/jina-bert-v2-qk-post-norm")
{
    Ok(Self::JinaCodeBert(config))  // Reconocido como JinaCodeBert
} else {
    Ok(Self::Bert(config))  // Todo lo demas: Bert estandar
}
```

El patron `jinaai/jina-bert-v2-qk-devlin-norm` no estaba registrado, por lo que TEI lo trataba como un Bert estandar. Al intentar cargar los pesos con la arquitectura Bert estandar, fallaba porque:

1. JinaBert usa **GEGLU (Gated Linear Units)** en la capa feed-forward, que tiene tensores con nombres diferentes (`mlp.gated_layers.weight` en vez de `intermediate.dense.weight`)
2. JinaBert usa **ALiBi (Attention with Linear Biases)** en vez de position embeddings absolutas
3. Los nombres de las capas de atencion son diferentes (`self_attn.qkv_proj` vs `attention.self.query`)

### Diferencia entre las variantes de JinaBert

| Variante | Patron en auto_map | Uso | Diferencia clave |
|----------|-------------------|-----|-----------------|
| `jina-bert-implementation` | JinaBert original | jina-embeddings-v2-base-en | Atencion estandar |
| `jina-bert-v2-qk-devlin-norm` | JinaBert V2 | jina-embeddings-v2-base-**es** | QK normalization estilo Devlin |
| `jina-bert-v2-qk-post-norm` | JinaCodeBert | jina-embeddings-v2-base-code | Post-normalization en Q/K |

La variante `qk-devlin-norm` aplica normalizacion a las matrices Q y K siguiendo el approach de Devlin (el autor de BERT), pero arquitecturalmente es compatible con el JinaBert estandar de TEI, no con JinaCodeBert.

## La Solucion

### Modificacion en el codigo fuente

**Archivo:** `backends/candle/src/lib.rs`
**Lineas:** 76-77 (agregadas)

```diff
  if name_or_path == "jinaai/jina-bert-implementation"
      || auto_config.contains("jinaai/jina-bert-implementation")
+     || name_or_path.starts_with("jinaai/jina-bert-v2-qk-devlin-norm")
+     || auto_config.contains("jinaai/jina-bert-v2-qk-devlin-norm")
  {
      Ok(Self::JinaBert(config))
```

Se usa `starts_with` en vez de `==` para cubrir posibles variaciones del path.

### Fork del repositorio

El fix se encuentra en: https://github.com/DiegoRojasVera2002/text-embeddings-inference

## Proceso de Compilacion

### Por que se necesita compilar desde source

TEI esta escrito en Rust y usa el framework [Candle](https://github.com/huggingface/candle) para inferencia en GPU. Las imagenes pre-compiladas de Hugging Face no incluyen nuestro fix, por lo que hay que compilar todo desde source.

### Requerimientos de compilacion

- **RAM:** ~32GB minimo (la compilacion de Rust con CUDA es muy intensiva en memoria)
- **Disco:** ~50GB (toolchains de CUDA + Rust + cache de compilacion)
- **CUDA Toolkit:** 12.2 (incluido en la imagen base de Docker)
- **Rust:** Instalado via rustup dentro del Docker

### Dockerfile multi-stage

El build usa un Dockerfile multi-stage con 3 etapas:

#### Etapa 1: `base-builder`
```dockerfile
FROM nvidia/cuda:12.2.0-devel-ubuntu22.04 AS base-builder
```
Instala las dependencias base:
- **sccache** (v0.10.0): Cache de compilacion para acelerar rebuilds
- **Rust** via rustup
- **cargo-chef** (v0.1.71): Herramienta para optimizar el cache de capas Docker con Rust
- **CARGO_BUILD_JOBS=4**: Limita la paralelizacion de compilacion para controlar uso de RAM

#### Etapa 2: `planner`
```dockerfile
FROM base-builder AS planner
```
Ejecuta `cargo chef prepare` que analiza las dependencias del proyecto y genera un `recipe.json`. Esto permite que Docker cachee la compilacion de dependencias separadamente del codigo fuente.

#### Etapa 3: `builder`
```dockerfile
FROM base-builder AS builder
ARG CUDA_COMPUTE_CAP=86
```
- **CUDA_COMPUTE_CAP=86**: Compute capability para NVIDIA A10G (la GPU de ml.g5.xlarge en SageMaker)
- Primero compila dependencias con `cargo chef cook` (cacheado entre builds)
- Luego compila el binario final con features:
  - `candle-cuda`: Backend CUDA con Flash Attention
  - `static-linking`: Linking estatico de CUDA para portabilidad
  - `http`: Servidor HTTP

#### Etapa 4: Runtime
```dockerfile
FROM nvidia/cuda:12.2.0-base-ubuntu22.04
```
Imagen final minima con solo el binario compilado y las librerias CUDA runtime.

### Imagen wrapper para SageMaker

SageMaker requiere que el contenedor maneje un argumento `serve` al arrancar. TEI no soporta esto, asi que se crea un wrapper (`Dockerfile.tei-jina-sagemaker`):

```dockerfile
FROM <ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest
COPY sagemaker-entrypoint.sh /usr/local/bin/sagemaker-entrypoint.sh
ENTRYPOINT ["/usr/local/bin/sagemaker-entrypoint.sh"]
```

El entrypoint ignora el argumento `serve` de SageMaker y arranca TEI con la configuracion correcta:

```bash
#!/bin/bash
export MODEL_ID="${HF_MODEL_ID}"
exec text-embeddings-router --port 8080 --json-output --pooling mean
```

El flag `--pooling mean` es critico porque Jina V2 fue entrenado con mean pooling. Sin el, TEI defaultea a CLS pooling al no encontrar `1_Pooling/config.json` en el modelo.

## Proceso de Build en EC2

La compilacion requiere ~32GB de RAM, mas de lo disponible en una workstation local (15GB). Se usa una instancia EC2 temporal.

### Pasos automatizados

1. **Crear IAM role** (`ec2-ecr-builder`) con permisos `AmazonEC2ContainerRegistryFullAccess`
2. **Lanzar EC2** `t3.2xlarge` (8 vCPUs, 32GB RAM) con:
   - AMI: Amazon Linux 2
   - Disco: 50GB gp3
   - User-data script que ejecuta todo automaticamente
3. **User-data script** ejecuta en orden:
   - Instala Docker y git
   - Clona el fork con el fix
   - Escribe el Dockerfile inline
   - Instala AWS CLI v2
   - Login a ECR
   - `docker build` con el Dockerfile
   - `docker push` a ECR
   - `shutdown -h now` (se apaga automaticamente)
4. **Proteccion contra fallas**: CloudWatch alarm que detiene la instancia si CPU < 5% por 30 minutos (en caso de que el build falle y no llegue al shutdown)

### Costo

- Instancia `t3.2xlarge`: $0.3328/hora
- Tiempo de build: ~1 hora
- **Costo total: ~$0.30**

## Push a ECR

### Repositorio

```
<ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest
```

### Estructura de la imagen final

La imagen en ECR contiene dos capas sobre la imagen base de CUDA:
1. Capa base de CUDA runtime (~520MB)
2. Binario `text-embeddings-router` compilado estaticamente
3. `sagemaker-entrypoint.sh` (wrapper para SageMaker)

### Despliegue en SageMaker

```python
# En registry.py se registra el modelo como TEI_CUSTOM
MODEL_REGISTRY.register_tei_custom(
    id="jina-v2-es-tei",
    name="Jina Embeddings V2 Spanish (TEI)",
    hf_model_id="jinaai/jina-embeddings-v2-base-es",
    dimension=768,
    max_tokens=8192,
    languages=["es", "en"],
    custom_image_uri="<ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest",
)
```

El deployer crea un `HuggingFaceModel` con la imagen custom de ECR y lo despliega en `ml.g5.xlarge`:

```python
model = HuggingFaceModel(
    role=self.role,
    image_uri=config.custom_image_uri,
    env={"HF_MODEL_ID": config.hf_model_id, "PORT": "8080"},
)
predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.g5.xlarge",
    endpoint_name="jina-v2-es-tei-tei",
)
```

## Verificacion

Al arrancar, los logs de SageMaker confirman que TEI reconoce el modelo como FlashJinaBert:

```
Starting FlashJinaBert model on Cuda(CudaDevice(DeviceId(1)))
Args { model_id: "jinaai/jina-embeddings-v2-base-es", pooling: Some(Mean), ... }
```
