# Arquitectura de Text Embeddings Inference (TEI)

## Vision General

TEI es un servidor de inferencia de embeddings escrito en Rust por Hugging Face. Esta optimizado para baja latencia y alto throughput usando:

- **Candle**: Framework de deep learning en Rust (alternativa a PyTorch)
- **Flash Attention v2**: Kernel CUDA optimizado para attention
- **Dynamic Batching**: Agrupa requests automaticamente para maximizar uso de GPU
- **Tokenizacion paralela**: Workers dedicados para tokenizar en paralelo

## Estructura de Modulos

```
text-embeddings-inference/
├── router/              # Servidor HTTP/gRPC + orquestacion
│   ├── src/
│   │   ├── main.rs      # Entry point, parseo de CLI args
│   │   ├── lib.rs       # Inicializacion del servidor, carga de modelo
│   │   └── http/
│   │       └── server.rs  # Endpoints HTTP (embed, predict, rerank)
│
├── core/                # Logica de inferencia de alto nivel
│   ├── src/
│   │   ├── infer.rs     # Orquestacion de inferencia, batching task
│   │   ├── queue.rs     # Cola de dynamic batching
│   │   ├── tokenization.rs  # Pipeline de tokenizacion
│   │   └── download.rs  # Descarga de modelos desde HF Hub
│
├── backends/            # Implementaciones de modelos
│   ├── candle/          # Backend principal (CPU/Metal/CUDA)
│   │   └── src/
│   │       ├── lib.rs   # Entry point del backend, deteccion de modelo
│   │       ├── models/  # Implementaciones de cada arquitectura
│   │       ├── layers/  # Capas reutilizables (linear, layernorm, etc)
│   │       └── alibi.rs # Position embeddings ALiBi
│   ├── core/            # Traits compartidos (Batch, Pool, ModelType)
│   ├── ort/             # Backend ONNX Runtime (alternativo)
│   └── python/          # Bridge a Python (alternativo)
│
├── proto/               # Definiciones Protocol Buffer
│   └── tei.proto        # Servicios gRPC (Embed, Predict, Rerank)
│
└── Cargo.toml           # Workspace Rust
```

## Flujo de una Request

### 1. Recepcion (router/src/http/server.rs)

```
Cliente HTTP POST /embed
  Body: {"inputs": ["texto 1", "texto 2"]}
  │
  ├── Adquiere permit del semaforo (limita concurrencia)
  └── Envia a tokenizacion
```

### 2. Tokenizacion (core/src/tokenization.rs)

```
Texto ──→ Tokenizer (HF tokenizers) ──→ ValidEncoding
  │                                         │
  │                                         ├── input_ids: [101, 2023, ...]
  │                                         ├── token_type_ids: [0, 0, ...]
  │                                         └── position_ids: [0, 1, 2, ...]
  │
  └── Workers paralelos (3 por defecto)
```

TEI usa la libreria `tokenizers` de Hugging Face (escrita en Rust) para tokenizar. Los workers corren en threads separados para no bloquear la inferencia.

### 3. Cola de Dynamic Batching (core/src/queue.rs)

```
Entries individuales ──→ Queue ──→ Batch
  │                                  │
  │  Entry {                         │  Batch {
  │    encoding,                     │    input_ids: [todos concatenados],
  │    response_tx,                  │    cumulative_seq_lengths: [0, 12, 25, ...],
  │  }                               │    pooled_indices: [0, 1, 2, ...],
  │                                  │    max_length: 25,
  └── VecDeque (FIFO)               │  }
                                     │
  Condiciones de corte:              │
  ├── max_batch_tokens (16384)       │
  ├── max_batch_requests (32)        │
  └── queue vacia                    │
```

El dynamic batching es clave para el throughput. En vez de procesar requests una por una, las agrupa en batches que maximizan el uso de la GPU. Hay dos estrategias:

- **Padded (JinaBert)**: `token_count = max_seq_len * batch_size`. Todas las secuencias se padean al largo maximo del batch.
- **Unpadded (FlashJinaBert)**: `token_count = sum(seq_lengths)`. No hay padding, cada secuencia mantiene su largo real.

### 4. Inferencia (backends/candle/src/lib.rs)

```
Batch ──→ CandleBackend.embed()
  │
  ├── model.forward(batch)
  │     │
  │     ├── Embeddings layer (word + position)
  │     ├── Encoder (N transformer layers)
  │     │     ├── Self-Attention (Flash Attention o standard)
  │     │     ├── GEGLU Feed-Forward
  │     │     └── LayerNorm + Residual
  │     │
  │     └── Pooling
  │           ├── CLS: primer token
  │           ├── Mean: promedio de todos los tokens
  │           └── LastToken: ultimo token
  │
  └── Dense layers (opcional, post-pooling)
```

### 5. Respuesta

```
Embeddings ──→ response_tx ──→ HTTP Response
  [768 floats]                   [[0.021, -0.023, ...]]
```

## Modelos Soportados en TEI

### Deteccion de modelo (lib.rs)

TEI lee el `config.json` del modelo y determina la arquitectura:

```rust
enum BertConfigWrapper {
    JinaBert(BertConfig),      // jinaai/jina-bert-implementation
    JinaCodeBert(BertConfig),  // jinaai/jina-bert-v2-qk-post-norm
    Bert(BertConfig),          // Todo lo demas (BERT, RoBERTa, etc)
}
```

Otras arquitecturas soportadas (no-Bert):
- DistilBert
- GTE (General Text Embeddings)
- Mistral
- ModernBert
- NomicBert
- Qwen2, Qwen3
- Gemma3

### Seleccion de implementacion

Para cada arquitectura, TEI elige entre implementacion standard o Flash:

```
Modelo detectado como JinaBert
  │
  ├── CUDA + F16 + Flash Attention disponible?
  │     └── SI: FlashJinaBertModel (flash_jina.rs)
  │
  └── NO (CPU, Metal, o F32):
        └── JinaBertModel (jina.rs)
```

## JinaBert vs FlashJinaBert

### JinaBert (jina.rs) - Implementacion estandar

**Componentes principales:**

```
JinaBertModel
  ├── JinaEmbeddings
  │     ├── word_embeddings: Embedding(vocab_size, hidden_size)
  │     ├── token_type_embeddings: Embedding(2, hidden_size)
  │     └── position_embeddings: Embedding(max_pos, hidden_size) [si no usa ALiBi]
  │
  ├── JinaBertEncoder
  │     └── layers: Vec<JinaBertLayer>
  │           ├── JinaAttention
  │           │     ├── qkv_proj: Linear(hidden, hidden*3)  [QKV fusionados]
  │           │     ├── dense: Linear(hidden, hidden)        [output projection]
  │           │     └── layer_norm: LayerNorm(hidden)
  │           │
  │           └── JinaBertLayer (feed-forward)
  │                 ├── gated_layers: Linear(hidden, intermediate*2)  [GEGLU]
  │                 ├── output: Linear(intermediate, hidden)
  │                 └── layer_norm: LayerNorm(hidden)
  │
  └── pool: Pool (CLS o Mean)
```

**Atencion estandar:**
```
Q, K, V = split(qkv_proj(hidden_states), 3)
attention_scores = Q @ K^T / sqrt(head_dim)
attention_scores += attention_bias  [ALiBi o mask]
attention_probs = softmax(attention_scores)
output = attention_probs @ V
```

**GEGLU (Gated Linear Unit):**
```
gated_output = gated_layers(hidden_states)
gated, linear = split(gated_output, 2)
output = gated * gelu(linear)
output = output_proj(output)
```

**Pooling (padded):**
```
CLS:  embeddings[:, 0, :]
Mean: sum(embeddings * attention_mask, dim=1) / seq_lengths
```

### FlashJinaBert (flash_jina.rs) - Implementacion optimizada

**Diferencias clave:**

| Aspecto | JinaBert | FlashJinaBert |
|---------|----------|---------------|
| Dispositivo | CPU, Metal, CUDA | Solo CUDA |
| Precision | F32, F16 | Solo F16 |
| Padding | Si (`is_padded=true`) | No (`is_padded=false`) |
| Atencion | Matmul + softmax manual | Flash Attention v2 kernel |
| ALiBi | Tensor 4D completo | Slopes 1D (integrado en kernel) |
| Memoria GPU | Mayor (padding) | Menor (sin padding) |
| Batching | `max_len * batch_size` tokens | `sum(seq_lengths)` tokens |

**Flash Attention:**
```
// En vez de:
// scores = Q @ K^T / sqrt(d)
// probs = softmax(scores + bias)
// output = probs @ V

// Flash Attention hace todo en un solo kernel CUDA:
output = flash_attn_varlen(Q, K, V, cu_seqlens, max_seqlen, alibi_slopes)
```

Flash Attention v2 es ~3x mas rapido que atencion estandar porque:
1. Evita materializar la matriz de atencion completa (O(N^2) memoria)
2. Usa tiling para maximizar cache hits en GPU
3. Funde las operaciones matmul + softmax + matmul en un solo kernel

**Pooling (unpadded):**
```
// No hay padding, se usa cu_seqlens para localizar cada secuencia
CLS:      outputs[cu_seqlens[i]]
LastToken: outputs[cu_seqlens[i+1] - 1]
Mean:     mean(outputs[cu_seqlens[i] : cu_seqlens[i+1]])
```

## ALiBi (Attention with Linear Biases)

Jina V2 usa ALiBi en vez de position embeddings tradicionales. ALiBi no aprende embeddings de posicion; en su lugar, agrega un bias lineal a los attention scores basado en la distancia entre tokens:

```
bias(i, j) = -slope * |i - j|
```

Donde `slope` es diferente para cada attention head, calculado como:

```
slopes = [2^(-8/n * i) for i in 1..n]
```

Esto permite que el modelo generalice a secuencias mas largas que las vistas durante entrenamiento.

En **JinaBert**: se construye un tensor 4D completo de bias y se suma a los attention scores.
En **FlashJinaBert**: se pasan las slopes directamente al kernel de Flash Attention, que aplica el bias internamente.

## Pooling: CLS vs Mean

### Determinacion del pooling

El pooling se determina en este orden de prioridad:

1. **CLI flag** `--pooling mean|cls|last_token|splade` (maxima prioridad)
2. **Archivo** `1_Pooling/config.json` del modelo en HF Hub
3. **Default**: CLS pooling (si no hay configuracion)

Para Jina V2 ES, el modelo no incluye `1_Pooling/config.json`, por lo que sin el flag `--pooling mean`, TEI defaultea a CLS. Esto produce embeddings de baja calidad porque Jina fue entrenado con mean pooling.

### Impacto en calidad

| Pooling | STS Spearman | Clasificacion |
|---------|--------------|---------------|
| Mean (correcto) | ~0.29* | 1.00 |
| CLS (incorrecto) | ~0.29* | 1.00 |

*El STS bajo en ambos casos se debe a diferencias numericas de Flash Attention, no al pooling.

## Dynamic Batching en Detalle

### Configuracion

```
--max-batch-tokens 16384    # Maximo tokens por batch
--max-batch-requests 32     # Maximo requests por batch
--max-client-batch-size 32  # Maximo textos por request del cliente
```

### Calculo de tokens por batch

**Padded (JinaBert):**
```
tokens_en_batch = max_seq_len_en_batch * num_requests
// Si hay 5 requests con largos [10, 20, 30, 15, 25]:
// tokens = 30 * 5 = 150 (se padea todo al maximo)
```

**Unpadded (FlashJinaBert):**
```
tokens_en_batch = sum(seq_lengths)
// Si hay 5 requests con largos [10, 20, 30, 15, 25]:
// tokens = 100 (sin padding, mas eficiente)
```

### Impacto en throughput

La diferencia entre padded y unpadded explica en parte por que FlashJinaBert es mucho mas rapido: no desperdicia computo en tokens de padding.

## Capas Auxiliares

### Linear (layers/linear.rs)
Capa lineal con optimizacion cuBLASLt para CUDA. Soporta bias opcional.

### LayerNorm (layers/layer_norm.rs)
Normalizacion de capa estandar. Usa implementacion optimizada de Candle.

### cuBLASLt (layers/cublaslt.rs)
Wrapper sobre la API cuBLASLt de NVIDIA para batch matrix multiplication optimizada. Usado en la atencion estandar (no Flash) para fusionar operaciones.
