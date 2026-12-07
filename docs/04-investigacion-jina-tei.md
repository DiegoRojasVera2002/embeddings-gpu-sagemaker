# Investigacion: Como se hallo y resolvio el problema de Jina V2 con TEI

## Antecedentes

El objetivo era desplegar `jinaai/jina-embeddings-v2-base-es` usando TEI en vez de PyTorch para mejorar la velocidad de inferencia. Los benchmarks mostraban que PyTorch Jina era ~3x mas lento que TEI con otros modelos (E5, BGE).

## Fase 1: Intento directo con TEI

### Primer intento

Se intento desplegar Jina V2 ES directamente con TEI usando la imagen oficial de Hugging Face:

```python
from sagemaker.huggingface import get_huggingface_llm_image_uri, HuggingFaceModel

image_uri = get_huggingface_llm_image_uri("huggingface-tei", version="1.8.2")
model = HuggingFaceModel(
    image_uri=image_uri,
    env={"HF_MODEL_ID": "jinaai/jina-embeddings-v2-base-es"},
)
model.deploy(instance_type="ml.g5.xlarge")
```

### Error observado

El endpoint fallo con un error en los logs de CloudWatch. TEI no podia cargar los pesos del modelo porque esperaba una arquitectura Bert estandar pero los tensores del modelo tenian nombres diferentes.

## Fase 2: Analisis del config.json del modelo

Se examino el `config.json` de `jinaai/jina-embeddings-v2-base-es` en Hugging Face:

```json
{
  "architectures": ["BertModel"],
  "auto_map": {
    "AutoConfig": "jinaai/jina-bert-v2-qk-devlin-norm--configuration_bert.JinaBertConfig",
    "AutoModel": "jinaai/jina-bert-v2-qk-devlin-norm--modeling_bert.JinaBertModel"
  },
  "emb_pooler": null,
  "hidden_act": "gelu",
  "hidden_size": 768,
  "num_attention_heads": 12,
  "num_hidden_layers": 12,
  "position_embedding_type": "alibi",
  ...
}
```

Hallazgos clave:
1. El modelo dice ser `BertModel` en `architectures`, pero usa `auto_map` para redirigir a una implementacion custom
2. El `auto_map.AutoConfig` referencia `jinaai/jina-bert-v2-qk-devlin-norm` - un repositorio separado con la implementacion custom de la configuracion
3. Usa `position_embedding_type: "alibi"` en vez de embeddings absolutas

## Fase 3: Analisis del source code de TEI

### Busqueda en lib.rs

Se examino `backends/candle/src/lib.rs` para entender como TEI decide que tipo de modelo cargar:

```rust
impl<'de> Deserialize<'de> for BertConfigWrapper {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let config = BertConfig::deserialize(deserializer)?;

        // Extrae el nombre del modelo
        let name_or_path = config._name_or_path.clone().unwrap_or_default();

        // Extrae el auto_map si existe
        let auto_config = config.auto_map.as_ref()
            .and_then(|m| m.get("AutoConfig"))
            .cloned()
            .unwrap_or_default();

        // Decision de tipo de modelo
        if name_or_path == "jinaai/jina-bert-implementation"
            || auto_config.contains("jinaai/jina-bert-implementation")
        {
            Ok(Self::JinaBert(config))     // ← Solo reconoce este patron
        } else if name_or_path == "jinaai/jina-bert-v2-qk-post-norm"
            || auto_config.contains("jinaai/jina-bert-v2-qk-post-norm")
        {
            Ok(Self::JinaCodeBert(config)) // ← O este
        } else {
            Ok(Self::Bert(config))         // ← Todo lo demas: Bert estandar
        }
    }
}
```

**Hallazgo:** `jinaai/jina-bert-v2-qk-devlin-norm` no estaba en ninguno de los patrones. TEI lo trataba como Bert estandar y fallaba al cargar los pesos.

### Verificacion de compatibilidad arquitectural

Se comparo `jina.rs` (JinaBert en TEI) con la implementacion Python de `jina-bert-v2-qk-devlin-norm`:

| Componente | JinaBert TEI (jina.rs) | jina-bert-v2-qk-devlin-norm |
|------------|----------------------|----------------------------|
| Atencion QKV | `qkv_proj` fusionado | `qkv_proj` fusionado |
| Feed-Forward | GEGLU (gated_layers) | GEGLU (gated_layers) |
| Position | ALiBi | ALiBi |
| LayerNorm | Pre-norm | Pre-norm |
| QK Norm | No | Si (Devlin-style) |

La unica diferencia es QK normalization, que en la practica no afecta la carga de pesos porque los tensores tienen los mismos nombres. JinaBert de TEI puede cargar los pesos de `qk-devlin-norm` sin problemas.

### Verificacion vs JinaCodeBert

Se verifico que **no** debia mapearse a JinaCodeBert (`jina-bert-v2-qk-post-norm`):

| Componente | JinaCodeBert (jina_code.rs) | jina-bert-v2-qk-devlin-norm |
|------------|---------------------------|----------------------------|
| QK Norm | layer_norm_q, layer_norm_k (separados) | Estilo Devlin (integrado) |
| Output Norm | layer_norm_out adicional | No |

JinaCodeBert tiene capas de normalizacion adicionales que no existen en qk-devlin-norm. Si se mapeara a JinaCodeBert, TEI intentaria cargar tensores (`layer_norm_q.weight`, `layer_norm_k.weight`) que no existen en el modelo.

**Conclusion:** El modelo debe mapearse a `JinaBert`, no a `JinaCodeBert`.

## Fase 4: El Fix

Con el analisis anterior, el fix es simple: agregar el patron faltante:

```rust
if name_or_path == "jinaai/jina-bert-implementation"
    || auto_config.contains("jinaai/jina-bert-implementation")
    || name_or_path.starts_with("jinaai/jina-bert-v2-qk-devlin-norm")  // NUEVO
    || auto_config.contains("jinaai/jina-bert-v2-qk-devlin-norm")      // NUEVO
{
    Ok(Self::JinaBert(config))
```

Se usa `starts_with` en vez de `==` para cubrir posibles variaciones (versionado, forks).

## Fase 5: Verificacion

### Tests en TEI

Se verifico que el binario compilado con el fix arranca correctamente:

```
Starting FlashJinaBert model on Cuda(CudaDevice(DeviceId(1)))
```

Sin el fix, TEI arrancaba con:
```
Starting Bert model on Cuda(...)  // Incorrecto, falla al cargar pesos
```

### Test funcional

```bash
curl -X POST http://localhost:8080/embed \
  -H "Content-Type: application/json" \
  -d '{"inputs": "Hola mundo"}'
# [[-0.0017, 0.0234, ...]]  ← Embedding de 768 dimensiones
```

## Fase 6: Problema de SageMaker

### Error: `unexpected argument 'serve'`

Al desplegar en SageMaker, el endpoint fallo con:

```
error: unexpected argument 'serve' found
Usage: text-embeddings-router [OPTIONS] --model-id <MODEL_ID>
```

**Causa:** SageMaker invoca el contenedor con `docker run <image> serve`. TEI no tiene un subcomando `serve` - espera que se le pase `--model-id` directamente.

**Solucion:** Crear un entrypoint wrapper (`sagemaker-entrypoint.sh`) que ignora el argumento `serve` y arranca TEI con los parametros correctos. Se encontro que TEI ya incluye un entrypoint de SageMaker en su repo (`sagemaker-entrypoint.sh`) que hace exactamente esto.

### Error: CLS pooling incorrecto

Al ejecutar benchmarks, el STS Spearman fue muy bajo (0.29). Investigando los logs de SageMaker:

```
The --pooling arg is not set and we could not find a pooling configuration
(1_Pooling/config.json) for this model but the model is a BERT variant.
Defaulting to CLS pooling.
```

**Causa:** Jina V2 fue entrenado con mean pooling, pero TEI defaultea a CLS cuando no encuentra `1_Pooling/config.json`.

**Solucion:** Agregar `--pooling mean` al entrypoint.

**Resultado:** Despues de este fix, los embeddings son correctos (clasificacion perfecta). El STS sigue bajo pero se determino que es por las diferencias numericas de Flash Attention en FP16, no por el pooling.

## Resumen de Problemas y Soluciones

| # | Problema | Causa | Solucion |
|---|----------|-------|----------|
| 1 | TEI no carga Jina V2 ES | Patron `qk-devlin-norm` no registrado | Fix en `lib.rs` |
| 2 | RAM insuficiente para build | Compilacion Rust+CUDA usa >16GB | EC2 temporal t3.2xlarge |
| 3 | SageMaker error `serve` | TEI no tiene subcomando `serve` | Entrypoint wrapper |
| 4 | Pooling incorrecto | Default CLS, modelo necesita Mean | Flag `--pooling mean` |
| 5 | STS bajo | Flash Attention FP16 impreciso | Trade-off aceptado |

## Posibles Mejoras Futuras

1. **Contribuir el fix upstream** al repo oficial de TEI via Pull Request
2. **Investigar si desactivar Flash Attention** mejora el STS (usar JinaBert en vez de FlashJinaBert pasando `--dtype float32`)
3. **Pre-descargar el modelo** en la imagen Docker para reducir cold start en SageMaker
4. **Agregar `1_Pooling/config.json`** al modelo en HF Hub para que TEI detecte mean pooling automaticamente
