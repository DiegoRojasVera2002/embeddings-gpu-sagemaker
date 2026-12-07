# Modos de Inferencia en SageMaker

## Modos Disponibles

SageMaker ofrece 4 modos de inferencia. Actualmente el proyecto solo implementa Realtime. Este documento describe los 4 modos, cuando usar cada uno, y como integrarlo al proyecto.

| Modo | Descripcion | Costo | Latencia | Caso de uso |
|------|-------------|-------|----------|-------------|
| **Realtime** (implementado) | Endpoint siempre activo | ~$1.01/hora constante | ~110ms | Baja latencia, pocas requests |
| **Batch Transform** | Procesa archivos en S3 | Solo mientras procesa | N/A (offline) | Millones de documentos |
| **Serverless** | Escala a cero | Por request | 1-5s (cold start) | Trafico impredecible/bajo |
| **Async** | Cola de requests | Endpoint activo | Segundos-minutos | Requests grandes/lentas |

## Estado Actual del Proyecto

El enum `InferenceMode` ya existe en `src/registry.py` (linea 14) pero **no esta integrado** en el deployer:

```python
class InferenceMode(Enum):
    REALTIME = "realtime"
    BATCH = "batch"
    SERVERLESS = "serverless"
    ASYNC = "async"
```

El deployer actual (`src/deployer.py`) solo usa `model.deploy()` que crea endpoints Realtime.

---

## Modo 1: Realtime (Actual)

### Como funciona

El endpoint esta activo 24/7 esperando requests. La GPU esta reservada exclusivamente.

```
Cliente → SageMaker Endpoint (siempre activo) → Respuesta inmediata (~110ms)
```

### Implementacion actual

`src/deployer.py`, lineas 56-72 (`_deploy_tei`) y 75-97 (`_deploy_tei_custom`):

```python
predictor = model.deploy(
    initial_instance_count=1,
    instance_type=config.instance_type,  # ml.g5.xlarge
    endpoint_name=config.endpoint_name,
)
```

### Cuando usarlo

- Necesitas respuesta inmediata (<200ms)
- Tienes trafico constante que justifica el costo
- Aplicaciones interactivas (busqueda en tiempo real, chat)

### Costo

~$1.01/hora = ~$24/dia = ~$730/mes (ml.g5.xlarge, siempre activo)

---

## Modo 2: Batch Transform

### Como funciona

Procesa un archivo de entrada en S3 y escribe las salidas en otro archivo en S3. No crea un endpoint persistente; levanta la instancia, procesa todo, y la apaga.

```
S3 (input.jsonl) → SageMaker Batch Job → S3 (output.jsonl)
```

### Cuando usarlo

- Procesar millones de documentos de golpe (ej. indexar toda una base de datos)
- No necesitas respuesta inmediata
- Quieres minimizar costos (solo pagas mientras procesa)

### Costo

Solo el tiempo de procesamiento. Ejemplo: 1 millon de documentos a 81.8 emb/s = ~3.4 horas = ~$3.43

### Integracion al proyecto

#### Formato de entrada (JSONL en S3)

```jsonl
{"inputs": ["texto 1"]}
{"inputs": ["texto 2"]}
{"inputs": ["texto 3", "texto 4", "texto 5"]}
```

#### Codigo para deployer.py

```python
from sagemaker.transformer import Transformer

def _batch_transform(self, config: ModelConfig, input_s3: str, output_s3: str) -> str:
    """Ejecuta batch transform sobre datos en S3."""

    if config.framework == Framework.TEI_CUSTOM:
        image_uri = config.custom_image_uri
    else:
        image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=config.tei_version)

    model = HuggingFaceModel(
        role=self.role,
        image_uri=image_uri,
        env={"HF_MODEL_ID": config.hf_model_id},
        sagemaker_session=self.session,
    )

    # Crear el modelo en SageMaker (sin endpoint)
    model.create(instance_type=config.instance_type)

    transformer = Transformer(
        model_name=model.name,
        instance_count=1,
        instance_type=config.instance_type,
        output_path=output_s3,
        strategy="SingleRecord",           # Un registro por invocacion
        assemble_with="Line",              # Salida JSONL
        max_payload=6,                     # MB por request
        sagemaker_session=self.session,
    )

    transformer.transform(
        data=input_s3,
        content_type="application/json",
        split_type="Line",                 # Divide por linea (JSONL)
        wait=True,
    )

    print(f"  Output: {output_s3}")
    return output_s3
```

#### Comando CLI propuesto

```bash
# Procesar archivo en S3
python cli.py batch jina-v2-es-tei \
    s3://mi-bucket/embeddings/input.jsonl \
    s3://mi-bucket/embeddings/output/
```

#### Preparar datos de entrada

```python
import json
import boto3

s3 = boto3.client("s3")
documents = ["texto 1", "texto 2", ...]  # Tu lista de documentos

# Crear JSONL con batches de 32 para maximizar throughput
batch_size = 32
lines = []
for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    lines.append(json.dumps({"inputs": batch}))

body = "\n".join(lines)
s3.put_object(Bucket="mi-bucket", Key="embeddings/input.jsonl", Body=body)
```

---

## Modo 3: Serverless Inference

### Como funciona

El endpoint escala a cero cuando no hay trafico. Cuando llega una request, SageMaker levanta un contenedor (cold start), procesa la request, y despues de un periodo de inactividad apaga el contenedor.

```
Request → Cold start (1-5s) → Inferencia → Respuesta
         (si ya esta caliente: ~200ms)
```

### Cuando usarlo

- Trafico bajo o impredecible (pocas requests por hora/dia)
- Quieres pagar solo por lo que usas
- Toleras cold starts de 1-5 segundos
- Desarrollo/staging/demos

### Limitaciones

- **No soporta GPU** en serverless (solo CPU). Esto es una limitacion importante para modelos de embeddings que son mucho mas rapidos en GPU
- Memoria maxima: 6GB
- Timeout maximo: 60 segundos
- Concurrencia maxima configurable

### Costo

- $0.0000XX por ms de procesamiento + $0.0000XX por GB de memoria
- Con 100 requests/dia: ~$0.50-2.00/mes (vs $730/mes en Realtime)

### Integracion al proyecto

#### Codigo para deployer.py

```python
from sagemaker.serverless import ServerlessInferenceConfig

def _deploy_serverless(self, config: ModelConfig) -> str:
    """Despliega en modo serverless (escala a cero)."""

    # Serverless no soporta GPU, usar TEI estandar en CPU
    image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=config.tei_version)

    model = HuggingFaceModel(
        role=self.role,
        image_uri=image_uri,
        env={"HF_MODEL_ID": config.hf_model_id},
        sagemaker_session=self.session,
    )

    serverless_config = ServerlessInferenceConfig(
        memory_size_in_mb=6144,            # 6GB (maximo)
        max_concurrency=5,                 # Requests simultaneas
        provisioned_concurrency=0,         # 0 = escala a cero
    )

    predictor = model.deploy(
        serverless_inference_config=serverless_config,
        endpoint_name=f"{config.id}-serverless",
    )

    print(f"  Endpoint (serverless): {config.id}-serverless")
    return f"{config.id}-serverless"
```

#### Comando CLI propuesto

```bash
python cli.py deploy jina-v2-es-tei --mode serverless
```

#### Consideraciones

- Como serverless no soporta GPU, solo es viable con modelos pequenos o usando ONNX Runtime en CPU
- La latencia sera significativamente mayor (~2-10s en cold start, ~500ms-1s caliente)
- Para TEI Custom (Jina V2 con GPU), serverless **no es viable**. Usar Realtime o Batch

---

## Modo 4: Async Inference

### Como funciona

Las requests se encolan en una cola SQS interna. SageMaker procesa la cola y escribe los resultados en S3. El endpoint puede escalar a cero instancias cuando la cola esta vacia.

```
Request → Cola SQS → SageMaker procesa → S3 (resultado)
                                        → SNS (notificacion)
```

### Cuando usarlo

- Requests que tardan mas de 60 segundos (payloads grandes)
- Quieres auto-scaling agresivo (incluyendo escalar a cero)
- No necesitas respuesta sincrona
- Procesamiento de colas de documentos

### Ventaja sobre Realtime

Con auto-scaling, el endpoint puede escalar a 0 instancias cuando no hay requests (como serverless) pero **si soporta GPU**.

### Costo

Similar a Realtime cuando esta activo, pero puede escalar a cero. Con auto-scaling configurado:
- 0 requests → 0 instancias → $0
- Requests en cola → escala a 1+ instancias → ~$1.01/hora por instancia

### Integracion al proyecto

#### Codigo para deployer.py

```python
from sagemaker.async_inference import AsyncInferenceConfig

def _deploy_async(self, config: ModelConfig) -> str:
    """Despliega en modo async (cola de requests, escala a cero)."""

    if config.framework == Framework.TEI_CUSTOM:
        image_uri = config.custom_image_uri
    else:
        image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=config.tei_version)

    model = HuggingFaceModel(
        role=self.role,
        image_uri=image_uri,
        env={
            "HF_MODEL_ID": config.hf_model_id,
            "PORT": "8080",
        },
        sagemaker_session=self.session,
    )

    async_config = AsyncInferenceConfig(
        output_path=f"s3://sagemaker-{self.region}-{self.account}/async-output/{config.id}/",
        max_concurrent_invocations_per_instance=4,
        # notification_config={              # Opcional: notificacion via SNS
        #     "SuccessTopic": "arn:aws:sns:...",
        #     "ErrorTopic": "arn:aws:sns:...",
        # },
    )

    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=config.instance_type,
        async_inference_config=async_config,
        endpoint_name=f"{config.id}-async",
    )

    # Configurar auto-scaling para escalar a cero
    aas = boto3.client("application-autoscaling", region_name=self.region)
    resource_id = f"endpoint/{config.id}-async/variant/AllTraffic"

    aas.register_scalable_target(
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        MinCapacity=0,                     # Escala a cero
        MaxCapacity=2,
    )

    aas.put_scaling_policy(
        PolicyName=f"{config.id}-async-scaling",
        ServiceNamespace="sagemaker",
        ResourceId=resource_id,
        ScalableDimension="sagemaker:variant:DesiredInstanceCount",
        PolicyType="TargetTrackingScaling",
        TargetTrackingScalingPolicyConfiguration={
            "TargetValue": 5.0,            # Requests en cola por instancia
            "CustomizedMetricSpecification": {
                "MetricName": "ApproximateBacklogSizePerInstance",
                "Namespace": "AWS/SageMaker",
                "Dimensions": [{"Name": "EndpointName", "Value": f"{config.id}-async"}],
                "Statistic": "Average",
            },
            "ScaleInCooldown": 600,        # 10 min antes de escalar a cero
            "ScaleOutCooldown": 60,        # 1 min para escalar hacia arriba
        },
    )

    print(f"  Endpoint (async): {config.id}-async")
    return f"{config.id}-async"
```

#### Cliente async

El cliente actual (`src/client.py`) usa `invoke_endpoint()` que es sincrono. Para async se necesita `invoke_endpoint_async()`:

```python
class AsyncEmbeddingsClient:
    """Cliente para endpoints async de SageMaker."""

    def __init__(self, endpoint_name: str, region: str = "us-east-2"):
        self.endpoint_name = endpoint_name
        self.runtime = boto3.client("sagemaker-runtime", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)

    def embed_async(self, texts: list[str]) -> str:
        """Envia request async, retorna la ubicacion S3 del resultado."""
        response = self.runtime.invoke_endpoint_async(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            InputLocation=self._upload_to_s3(texts),  # S3 input
        )
        return response["OutputLocation"]  # S3 output (cuando este listo)

    def get_result(self, output_location: str, timeout: int = 300) -> list:
        """Espera y descarga el resultado de S3."""
        import time
        bucket, key = self._parse_s3_uri(output_location)
        start = time.time()
        while time.time() - start < timeout:
            try:
                obj = self.s3.get_object(Bucket=bucket, Key=key)
                return json.loads(obj["Body"].read())
            except self.s3.exceptions.NoSuchKey:
                time.sleep(2)
        raise TimeoutError(f"Resultado no disponible despues de {timeout}s")

    def _upload_to_s3(self, texts: list[str]) -> str:
        """Sube el input a S3 y retorna la URI."""
        import uuid
        bucket = f"sagemaker-{self.region}-{self.account}"
        key = f"async-input/{uuid.uuid4()}.json"
        self.s3.put_object(
            Bucket=bucket, Key=key,
            Body=json.dumps({"inputs": texts}),
        )
        return f"s3://{bucket}/{key}"

    def _parse_s3_uri(self, uri: str):
        parts = uri.replace("s3://", "").split("/", 1)
        return parts[0], parts[1]
```

#### Comando CLI propuesto

```bash
python cli.py deploy jina-v2-es-tei --mode async
```

---

## Comparativa de Modos

### Costo mensual estimado (ml.g5.xlarge)

| Modo | 10 req/dia | 100 req/dia | 1000 req/dia | 24/7 constante |
|------|-----------|------------|-------------|----------------|
| Realtime | $730 | $730 | $730 | $730 |
| Batch | ~$0.05 | ~$0.50 | ~$5 | N/A |
| Serverless | N/A (no GPU) | N/A | N/A | N/A |
| Async (escala a 0) | ~$1 | ~$10 | ~$50 | ~$730 |

### Latencia

| Modo | Cold start | Caliente | P95 |
|------|-----------|----------|-----|
| Realtime | N/A (siempre activo) | ~110ms | ~120ms |
| Batch | N/A (offline) | N/A | N/A |
| Serverless | 1-5s | ~500ms | ~5s |
| Async (escala a 0) | 5-10 min | ~110ms | Variable |

### Decision tree

```
Necesitas respuesta inmediata (<200ms)?
├── SI → Realtime
└── NO
    ├── Procesar millones de documentos offline?
    │   └── SI → Batch Transform
    └── Trafico bajo/impredecible?
        ├── SI, y tolero cold start de minutos
        │   └── Async (con auto-scaling a 0)
        └── SI, y no necesito GPU
            └── Serverless
```

---

## Plan de Implementacion

Para integrar los 4 modos al proyecto, se necesitan estos cambios:

### 1. registry.py

Agregar campo `inference_mode` a `ModelConfig`:

```python
@dataclass
class ModelConfig:
    # ... campos existentes ...
    inference_mode: InferenceMode = InferenceMode.REALTIME
    # Async/Batch config
    s3_output_path: Optional[str] = None
    max_concurrency: int = 5
    min_instances: int = 0
    max_instances: int = 2
```

### 2. deployer.py

Agregar metodos `_deploy_serverless()`, `_deploy_async()`, `_batch_transform()` como se muestra arriba. Modificar `deploy()` para rutear segun el modo:

```python
def deploy(self, config: ModelConfig) -> str:
    if config.inference_mode == InferenceMode.BATCH:
        return self._batch_transform(config, input_s3, output_s3)
    elif config.inference_mode == InferenceMode.SERVERLESS:
        return self._deploy_serverless(config)
    elif config.inference_mode == InferenceMode.ASYNC:
        return self._deploy_async(config)
    else:
        # Realtime (actual)
        ...
```

### 3. client.py

Agregar `AsyncEmbeddingsClient` y `BatchClient` como clases separadas.

### 4. cli.py

Agregar flag `--mode` al comando deploy:

```bash
python cli.py deploy jina-v2-es-tei --mode async
python cli.py deploy jina-v2-es-tei --mode serverless
python cli.py batch jina-v2-es-tei s3://input s3://output
```

### Prioridad recomendada

1. **Async** (mas util: soporta GPU + escala a cero = ahorra costos)
2. **Batch Transform** (util para indexacion masiva)
3. **Serverless** (limitado: no soporta GPU)
