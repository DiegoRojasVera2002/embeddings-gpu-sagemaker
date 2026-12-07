#!/usr/bin/env python3
"""
CLI para gestionar embeddings en SageMaker.

Uso:
    python cli.py list                            # Lista modelos registrados
    python cli.py status                          # Lista endpoints activos
    python cli.py deploy <model_id>               # Despliega (realtime)
    python cli.py deploy <model_id> async         # Despliega (async, scale-to-zero)
    python cli.py delete <endpoint_name>          # Elimina un endpoint
    python cli.py benchmark speed                 # Benchmark de velocidad
    python cli.py benchmark quality               # Benchmark de calidad
    python cli.py embed <endpoint> "texto"        # Genera embedding (realtime)
    python cli.py embed-async <endpoint> "texto"  # Genera embedding (async)
"""
import sys
import os
import warnings
import logging

# Silenciar warnings y logs de SageMaker ANTES del import
warnings.filterwarnings("ignore")
logging.getLogger("sagemaker").setLevel(logging.ERROR)
logging.getLogger("sagemaker.config").setLevel(logging.ERROR)
logging.getLogger("botocore").setLevel(logging.ERROR)

# Silenciar stderr durante import de sagemaker (JumpStart traceback)
import io
_stderr = sys.stderr
sys.stderr = io.StringIO()
import sagemaker
sys.stderr = _stderr
from src.registry import MODEL_REGISTRY
from src.deployer import Deployer
from src.benchmarks import SpeedBenchmark, QualityBenchmark
from src.client import EmbeddingsClient, AsyncEmbeddingsClient

REGION = "us-east-2"

def cmd_list():
    """Lista modelos registrados."""
    print("Modelos registrados:")
    print("-" * 60)
    for mid, config in MODEL_REGISTRY.all().items():
        print(f"  {mid:<20} {config.framework.value:<10} {config.hf_model_id}")

def cmd_status():
    """Lista endpoints activos."""
    deployer = Deployer(region=REGION)
    endpoints = deployer.list_endpoints()
    print("Endpoints activos:")
    print("-" * 60)
    for ep in endpoints:
        status_icon = "●" if ep["status"] == "InService" else "○"
        print(f"  {status_icon} {ep['name']:<35} {ep['status']}")

def cmd_deploy(model_id: str, mode: str = "realtime"):
    """Despliega un modelo."""
    config = MODEL_REGISTRY.get(model_id)
    deployer = Deployer(region=REGION)
    if mode == "async":
        deployer.deploy_async(config)
    else:
        deployer.deploy(config)

def cmd_delete(endpoint_name: str):
    """Elimina un endpoint."""
    deployer = Deployer(region=REGION)
    deployer.delete(endpoint_name)

def cmd_benchmark(bench_type: str):
    """Ejecuta benchmark."""
    deployer = Deployer(region=REGION)
    endpoints = {ep["name"] for ep in deployer.list_endpoints() if ep["status"] == "InService"}

    # Filtrar modelos con endpoints activos
    configs = [c for c in MODEL_REGISTRY.all().values() if c.endpoint_name in endpoints]

    if not configs:
        print("No hay endpoints activos para benchmark")
        return

    print(f"Modelos a evaluar: {[c.id for c in configs]}")

    if bench_type == "speed":
        bench = SpeedBenchmark()
        bench.run(configs, REGION)
        bench.save("benchmark_speed")
    elif bench_type == "quality":
        bench = QualityBenchmark()
        bench.run(configs, REGION)
        bench.save("benchmark_quality")
    else:
        print(f"Tipo de benchmark desconocido: {bench_type}")

def cmd_embed(endpoint_name: str, text: str):
    """Genera embedding para un texto."""
    client = EmbeddingsClient(endpoint_name, REGION)
    emb = client.embed(text)
    print(f"Endpoint: {endpoint_name}")
    print(f"Dimension: {len(emb[0])}")
    print(f"Embedding: {emb[0][:5].tolist()}...")

def cmd_search(endpoint_name: str, query: str):
    """Busca documentos similares."""
    docs = [
        "Python es un lenguaje de programación versátil",
        "El machine learning revoluciona la industria",
        "Los gatos son mascotas populares",
        "AWS ofrece servicios de cloud computing",
        "El fútbol es el deporte más popular del mundo",
    ]
    client = EmbeddingsClient(endpoint_name, REGION)
    results = client.search(query, docs, top_k=3)
    print(f"Query: {query}")
    print("-" * 50)
    for idx, score, doc in results:
        print(f"  [{score:.3f}] {doc}")

def cmd_embed_async(endpoint_name: str, text: str):
    """Genera embedding usando endpoint async."""
    client = AsyncEmbeddingsClient(endpoint_name, REGION)
    emb = client.embed(text)
    print(f"Endpoint: {endpoint_name}")
    print(f"Dimension: {len(emb[0])}")
    print(f"Embedding: {emb[0][:5].tolist()}...")

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]

    if cmd == "list":
        cmd_list()
    elif cmd == "status":
        cmd_status()
    elif cmd == "deploy" and len(sys.argv) > 2:
        mode = sys.argv[3] if len(sys.argv) > 3 else "realtime"
        cmd_deploy(sys.argv[2], mode)
    elif cmd == "delete" and len(sys.argv) > 2:
        cmd_delete(sys.argv[2])
    elif cmd == "benchmark" and len(sys.argv) > 2:
        cmd_benchmark(sys.argv[2])
    elif cmd == "embed" and len(sys.argv) > 3:
        cmd_embed(sys.argv[2], sys.argv[3])
    elif cmd == "embed-async" and len(sys.argv) > 3:
        cmd_embed_async(sys.argv[2], sys.argv[3])
    elif cmd == "search" and len(sys.argv) > 3:
        cmd_search(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)

if __name__ == "__main__":
    main()
