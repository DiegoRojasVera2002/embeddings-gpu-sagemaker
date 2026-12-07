# Embeddings on GPU with AWS SageMaker: deploy and benchmark

A small framework and CLI to deploy open-source embedding models to **AWS SageMaker GPU endpoints**
and compare them on **speed and semantic quality**. The headline result: a custom
**Text Embeddings Inference (TEI)** image for `jina-embeddings-v2-base-es` serves
**81.8 embeddings/s, 10× PyTorch and 3× standard TEI** on a single NVIDIA A10G.

> **Team project** developed with the **LeSandBox** team. This public copy has fresh history,
> and account-specific identifiers were replaced with `<ACCOUNT_ID>`.

![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-FF9900?logo=amazonaws&logoColor=white)
![Hugging Face TEI](https://img.shields.io/badge/Hugging%20Face-TEI-FFD21E?logo=huggingface&logoColor=black)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ECR-2496ED?logo=docker&logoColor=white)

## Results

GPU: **NVIDIA A10G** (`ml.g5.xlarge`), region `us-east-2`.

**Speed**

| Model | Serving | Latency (1) | Latency (5) | Throughput | Batch 32 |
|---|---|---|---|---|---|
| multilingual-e5-large-instruct | TEI | 145 ms | 200 ms | 27.4 emb/s | 778 ms |
| bge-m3 | TEI | 169 ms | 197 ms | 26.8 emb/s | 825 ms |
| jina-v2-base-es | PyTorch | 179 ms | 749 ms | 8.3 emb/s | 3580 ms |
| **jina-v2-base-es** | **TEI (custom image)** | **110 ms** | **119 ms** | **81.8 emb/s** | **152 ms** |

**Semantic quality**

| Model | Serving | STS Spearman | Classification | Separation |
|---|---|---|---|---|
| multilingual-e5-large-instruct | TEI | 0.882 | 1.00 | 0.039 |
| bge-m3 | TEI | 0.947 | 1.00 | 0.118 |
| jina-v2-base-es | PyTorch | **0.954** | 1.00 | **0.167** |
| jina-v2-base-es | TEI (custom) | 0.292 | 1.00 | – |

**Takeaways**

- **Best balance: `bge-m3` on TEI.** Good speed, strong quality and an 8k-token context.
- **Highest throughput: Jina on custom TEI**, ideal for bulk indexing.
- **Speed vs fidelity trade-off:** TEI's flash-attention implementation (`FlashJinaBert`) introduces
  floating-point differences that hurt fine-grained similarity ranking (STS 0.29) while classification
  is unaffected. If ranking quality matters, use the PyTorch Jina endpoint or `bge-m3`. The investigation is
  documented in [`docs/04-investigacion-jina-tei.md`](docs/04-investigacion-jina-tei.md).

## What's inside

- **Model registry** (`src/registry.py`) with four configurations: model ID, serving framework, dimension, context length
- **Deployer** (`src/deployer.py`) for SageMaker **real-time and async** endpoints (serverless and batch transform are compared in doc 05)
- **Client** (`src/client.py`) for sync and async inference (async payloads go through S3)
- **Benchmarks** (`src/benchmarks.py`): latency at batch 1/5/32, throughput, STS Spearman, classification and separation
- **Custom TEI image** built and pushed to ECR so Jina v2, unsupported by stock TEI at the time, could run
  (see [`docs/01-tei-jina-fix.md`](docs/01-tei-jina-fix.md))

## Usage

```bash
uv sync
export AWS_PROFILE=... AWS_REGION=us-east-2 AWS_ACCOUNT_ID=...

python cli.py list                      # available models
python cli.py deploy bge-m3             # create a GPU endpoint
python cli.py status
python cli.py embed bge-m3-tei "Hola mundo"
python cli.py benchmark speed           # or: quality
python cli.py delete bge-m3-tei         # don't forget: GPU endpoints bill per hour
```

Requires an IAM role named `sagemaker_execution_role` with SageMaker, ECR and S3 access.

## Docs

| Doc | Topic |
|---|---|
| [01-tei-jina-fix](docs/01-tei-jina-fix.md) | Building a TEI image that serves Jina v2 |
| [02-tei-architecture](docs/02-tei-architecture.md) | How TEI works (router, batching, flash attention) |
| [03-benchmarks](docs/03-benchmarks.md) | Methodology and full results |
| [04-investigacion-jina-tei](docs/04-investigacion-jina-tei.md) | Why TEI changes Jina's similarity scores |
| [05-sagemaker-inference-modes](docs/05-sagemaker-inference-modes.md) | Real-time vs async vs serverless vs batch |

Docs are in Spanish. `legacy/` keeps the earlier deployment scripts for reference.

---

Developed by the LeSandBox team · code and benchmarks by [Diego Rojas](https://github.com/DiegoRojasVera2002).
