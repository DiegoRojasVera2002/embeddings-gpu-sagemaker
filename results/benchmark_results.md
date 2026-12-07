# Benchmark Results: Embeddings Inference Frameworks

**GPU:** NVIDIA A10G (ml.g5.xlarge) | **Dataset:** 18 textos | **Date:** 2026-01-26

## Summary

| Framework | Model | Dim | Latency 1 (ms) | Latency 5 (ms) | Throughput (emb/s) |
|-----------|-------|-----|----------------|----------------|--------------------|
| TEI_E5 | intfloat/multilingual-e5-large | 1024 | 144.9 | 199.7 | 27.4 |
| TEI_BGE | BAAI/bge-m3 | 1024 | 168.9 | 196.8 | 26.8 |
| PyTorch_Jina | jinaai/jina-embeddings-v2-base | 768 | 179.2 | 748.7 | 8.3 |
| TEI_Jina_Custom | jinaai/jina-embeddings-v2-base | 768 | 109.7 | 119.3 | 81.8 |

## Batch Size Scaling

| Framework | Batch 1 | Batch 5 | Batch 10 | Batch 16 | Batch 32 |
|-----------|---------|---------|----------|----------|----------|
| TEI_E5 | 194.5ms | 163.8ms | 389.0ms | 471.7ms | 778.0ms |
| TEI_BGE | 184.2ms | 153.5ms | 337.9ms | 533.9ms | 824.7ms |
| PyTorch_Jina | 176.1ms | 946.1ms | 1283.7ms | 2249.7ms | 3579.6ms |
| TEI_Jina_Custom | 108.0ms | 113.2ms | 119.6ms | 127.3ms | 151.6ms |
