# Integración de jinaai/jina-embeddings-v2-base-es con Text Embeddings Inference (TEI)

## Contexto

El modelo `jinaai/jina-embeddings-v2-base-es` no era compatible con TEI out-of-the-box. Al intentar cargarlo, TEI no reconocía la arquitectura del modelo y fallaba con el error:

```
Could not start backend: cannot retrieve non-contiguous tensors
Layout { shape: [2, 768], stride: [768, 1], start_offset: 46891008 }
```

Este error fue reportado en [HuggingFace Discussion #4](https://huggingface.co/jinaai/jina-embeddings-v2-base-es/discussions/4).

## Diagnóstico

### Análisis del config.json del modelo

El `config.json` de `jina-embeddings-v2-base-es` contiene:

```json
{
  "_name_or_path": "jinaai/jina-bert-v2-qk-devlin-norm-1e-2",
  "auto_map": {
    "AutoConfig": "jinaai/jina-bert-v2-qk-devlin-norm-1e-2--configuration_bert.JinaBertConfig"
  },
  "model_type": "bert"
}
```

### Cómo TEI enruta los modelos

TEI usa un deserializador custom `BertConfigWrapper` en `backends/candle/src/lib.rs` que inspecciona los campos `_name_or_path` y `auto_map.AutoConfig` del `config.json` para determinar qué implementación usar:

- `JinaBert` -> para modelos con referencia a `jinaai/jina-bert-implementation`
- `JinaCodeBert` -> para modelos con referencia a `jinaai/jina-bert-v2-qk-post-norm`
- `Bert` (genérico) -> para todo lo demás

El modelo español referencia `jinaai/jina-bert-v2-qk-devlin-norm-1e-2`, que no estaba contemplado en ninguna de las condiciones. TEI lo trataba como un `Bert` genérico, lo cual causaba el fallo al cargar los pesos.

### Error de non-contiguous tensors

Este error ocurría específicamente al cargar `pytorch_model.bin`. El formato safetensors no tiene este problema. Versiones más recientes del modelo ya incluyen archivos `.safetensors` en el repositorio de HuggingFace.

## Cambio realizado

### Archivo: `backends/candle/src/lib.rs`

Se agregaron dos condiciones al deserializador de `BertConfigWrapper` para reconocer el modelo español como `JinaBert`:

```rust
// ANTES (líneas 75-81):
if name_or_path == "jinaai/jina-bert-implementation"
    || auto_config.contains("jinaai/jina-bert-implementation")
{
    Ok(Self::JinaBert(config))
}

// DESPUÉS (líneas 75-83):
if name_or_path == "jinaai/jina-bert-implementation"
    || auto_config.contains("jinaai/jina-bert-implementation")
    || name_or_path.starts_with("jinaai/jina-bert-v2-qk-devlin-norm")
    || auto_config.contains("jinaai/jina-bert-v2-qk-devlin-norm")
{
    Ok(Self::JinaBert(config))
}
```

Se usa `starts_with` y `contains` en lugar de igualdad exacta para cubrir variantes como `jina-bert-v2-qk-devlin-norm-1e-2` u otras posibles versiones futuras con el mismo prefijo.

### Archivo: `backends/candle/tests/test_jina_es.rs` (nuevo)

Test de compatibilidad que verifica:

1. Descarga del modelo desde HuggingFace Hub
2. Carga correcta como `JinaBert` (no como `Bert` genérico)
3. Generación de embeddings con texto en español
4. Consistencia entre embeddings individuales y en batch

```rust
#[test]
fn test_jina_base_es() -> Result<()> {
    let (model_root, _) =
        download_artifacts("jinaai/jina-embeddings-v2-base-es", None, None)?;
    let tokenizer = load_tokenizer(&model_root)?;

    let backend = CandleBackend::new(
        &model_root,
        "float32".to_string(),
        ModelType::Embedding(Pool::Mean),
        None,
    )?;

    // Genera embeddings con texto en español
    let input_batch = batch(
        vec![
            tokenizer.encode("¿Qué es el aprendizaje profundo?", true).unwrap(),
            tokenizer.encode("El aprendizaje profundo es...", true).unwrap(),
            tokenizer.encode("¿Qué es el aprendizaje profundo?", true).unwrap(),
        ],
        [0, 1, 2].to_vec(),
        vec![],
    );

    // Verifica que los embeddings idénticos sean iguales (cosine > 0.999)
    assert_eq!(embeddings_batch[0], embeddings_single[0]);
    assert_eq!(embeddings_batch[2], embeddings_single[0]);
}
```

## Verificación

### Test unitario

```bash
CFLAGS="-std=gnu11 -Wno-error" cargo insta test --accept \
  --package text-embeddings-backend-candle \
  --test test_jina_es -- test_jina_base_es
```

Resultado: el modelo cargó correctamente como `JinaBert`, generó embeddings de 768 dimensiones y los snapshots fueron creados en `backends/candle/tests/snapshots/`.

### Servidor HTTP local

```bash
CFLAGS="-std=gnu11 -Wno-error" cargo run --release -p text-embeddings-router \
  -- --model-id jinaai/jina-embeddings-v2-base-es --port 8080
```

Log del servidor confirmando el routing correcto:
```
Starting JinaBert model on Cpu
```

Prueba con curl:
```bash
curl "http://192.168.0.104:8080/embed" -H "Content-Type: application/json" -d '{"inputs": "Hola, esto es una prueba"}'
```

Respuesta: vector de 768 dimensiones generado correctamente.

Prueba batch:
```bash
curl "http://192.168.0.104:8080/embed" -H "Content-Type: application/json" -d '{"inputs": ["Frase uno", "Frase dos", "Frase tres"]}'
```

Respuesta: 3 vectores de 768 dimensiones cada uno.

## Especificaciones del modelo

| Propiedad | Valor |
|---|---|
| Modelo | `jinaai/jina-embeddings-v2-base-es` |
| Arquitectura | JinaBert (ALiBi position embeddings) |
| Dimensiones del embedding | 768 |
| Max tokens | 8192 |
| Idiomas | Español, Inglés |
| Pooling | Mean |
| Licencia | Apache 2.0 |

## Despliegue en Amazon SageMaker

Para desplegar en SageMaker con GPU:

1. Construir imagen Docker de TEI con el cambio en `lib.rs`
2. Subir a Amazon ECR
3. Crear endpoint con `ml.g5.xlarge` (GPU NVIDIA A10G)

```python
from sagemaker.model import Model

model = Model(
    image_uri="ACCOUNT.dkr.ecr.REGION.amazonaws.com/tei-jina-es:latest",
    role="arn:aws:iam::ACCOUNT:role/sagemaker-role",
    env={
        "MODEL_ID": "jinaai/jina-embeddings-v2-base-es",
        "DTYPE": "float16",
        "POOLING": "mean",
    },
)

predictor = model.deploy(
    instance_type="ml.g5.xlarge",
    initial_instance_count=1,
    endpoint_name="jina-embeddings-es",
)
```

## Nota sobre compilación en Fedora/GCC 15+

GCC 15 trata warnings de C como errores en la dependencia `onig_sys`. Para compilar localmente se requiere:

```bash
export CFLAGS="-std=gnu11 -Wno-error"
```

Esto no afecta al build Docker de TEI, que usa una imagen base con GCC compatible.
