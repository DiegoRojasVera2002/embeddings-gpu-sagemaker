#!/usr/bin/env python3
"""
Benchmark de Frameworks de Inferencia para Embeddings
GPU: NVIDIA A10G (ml.g5.xlarge) - AWS SageMaker
"""
import boto3
import json
import time
import statistics
from datetime import datetime

REGION = "us-east-2"
ENDPOINTS = {
    "TEI_E5": {"name": "e5-multilingual-large-tei", "model": "intfloat/multilingual-e5-large-instruct", "dim": 1024},
    "TEI_BGE": {"name": "bge-m3-tei", "model": "BAAI/bge-m3", "dim": 1024},
    "PyTorch_Jina": {"name": "jina-embeddings-v2-es-endpoint", "model": "jinaai/jina-embeddings-v2-base-es", "dim": 768},
}

# Dataset de prueba - textos variados en longitud (corto, medio, largo)
DATASET = [
    # Cortos (< 20 palabras)
    "Hola mundo", "Buenos días", "Machine learning es fascinante",
    "Los embeddings capturan semántica", "Python es genial para ML",
    "AWS SageMaker facilita deployments", "La IA está transformando industrias",
    "Vectores densos representan texto", "Inferencia en GPU es rápida",
    "Transformers revolucionaron NLP",
    # Medios (20-50 palabras)
    "El aprendizaje automático es una rama de la inteligencia artificial que permite a las computadoras aprender de datos sin ser programadas explícitamente para cada tarea específica.",
    "Los modelos de embeddings convierten texto en vectores numéricos densos que capturan el significado semántico, permitiendo comparar similitud entre documentos.",
    "Amazon SageMaker es un servicio completamente administrado que permite a los desarrolladores construir, entrenar y desplegar modelos de machine learning rápidamente.",
    "La optimización de inferencia es crucial para aplicaciones de producción donde la latencia y el throughput determinan la experiencia del usuario final.",
    "Text Embeddings Inference es un servidor de alto rendimiento desarrollado por HuggingFace específicamente optimizado para generar embeddings de texto.",
    # Largos (50+ palabras)
    "La inteligencia artificial ha experimentado un crecimiento exponencial en los últimos años, impulsada principalmente por avances en deep learning y la disponibilidad de grandes cantidades de datos. Los modelos de lenguaje como BERT, GPT y sus variantes han demostrado capacidades sorprendentes en tareas de procesamiento de lenguaje natural, desde traducción hasta generación de texto.",
    "Los sistemas de búsqueda semántica utilizan embeddings para encontrar documentos relevantes basándose en el significado en lugar de coincidencias exactas de palabras clave. Esto permite resultados más precisos y relevantes, especialmente cuando los usuarios expresan sus consultas de diferentes maneras o cuando los documentos usan sinónimos.",
    "El despliegue de modelos de machine learning en producción presenta desafíos únicos como la gestión de recursos computacionales, el monitoreo de rendimiento, la actualización de modelos sin interrumpir el servicio, y la optimización de costos mientras se mantiene una calidad de servicio aceptable para los usuarios.",
]

def get_clients():
    return boto3.client('sagemaker-runtime', region_name=REGION), boto3.client('sagemaker', region_name=REGION)

def invoke(runtime, endpoint, texts):
    start = time.perf_counter()
    try:
        resp = runtime.invoke_endpoint(EndpointName=endpoint, ContentType="application/json", Body=json.dumps({"inputs": texts}))
        result = json.loads(resp['Body'].read())
        return (time.perf_counter() - start) * 1000, len(result), None
    except Exception as e:
        return (time.perf_counter() - start) * 1000, 0, str(e)

def benchmark_latency(runtime, endpoint, texts, n=20):
    latencies = []
    for _ in range(n):
        ms, count, err = invoke(runtime, endpoint, texts)
        if err: return {"error": err}
        latencies.append(ms)
    return {"min": min(latencies), "max": max(latencies), "mean": statistics.mean(latencies),
            "median": statistics.median(latencies), "p95": sorted(latencies)[int(len(latencies)*0.95)],
            "stdev": statistics.stdev(latencies) if len(latencies) > 1 else 0}

def benchmark_throughput(runtime, endpoint, texts, duration=10):
    total_emb, total_req, start = 0, 0, time.perf_counter()
    errors = 0
    while (time.perf_counter() - start) < duration:
        ms, count, err = invoke(runtime, endpoint, texts)
        if err: errors += 1; continue
        total_emb += count
        total_req += 1
    elapsed = time.perf_counter() - start
    return {"total_embeddings": total_emb, "total_requests": total_req, "errors": errors,
            "emb_per_sec": total_emb / elapsed if elapsed > 0 else 0,
            "req_per_sec": total_req / elapsed if elapsed > 0 else 0}

def benchmark_batch_sizes(runtime, endpoint, base_texts, sizes=[1, 2, 5, 10, 16, 32]):
    results = {}
    for bs in sizes:
        texts = (base_texts * ((bs // len(base_texts)) + 1))[:bs]
        latencies = []
        for _ in range(10):
            ms, count, err = invoke(runtime, endpoint, texts)
            if err: results[bs] = {"error": err}; break
            latencies.append(ms)
        else:
            results[bs] = {"mean_ms": statistics.mean(latencies), "per_emb_ms": statistics.mean(latencies) / bs}
    return results

def check_endpoint(sm, name):
    try:
        status = sm.describe_endpoint(EndpointName=name)['EndpointStatus']
        return status == 'InService', status
    except: return False, "NotFound"

def run():
    print("=" * 70)
    print("BENCHMARK: Embeddings Inference Frameworks")
    print(f"GPU: NVIDIA A10G (ml.g5.xlarge) | Dataset: {len(DATASET)} textos")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 70)

    runtime, sm = get_clients()
    results = {"timestamp": datetime.now().isoformat(), "gpu": "NVIDIA A10G", "instance": "ml.g5.xlarge",
               "dataset_size": len(DATASET), "frameworks": {}}

    for fw, cfg in ENDPOINTS.items():
        print(f"\n[{fw}] {cfg['model']} (dim={cfg['dim']})")
        ok, status = check_endpoint(sm, cfg['name'])
        if not ok:
            print(f"  SKIP: {status}")
            results["frameworks"][fw] = {"status": status, "error": "endpoint not available"}
            continue

        fw_results = {"model": cfg['model'], "dimension": cfg['dim'], "endpoint": cfg['name'], "tests": {}}

        # Warmup
        print("  Warmup...", end=" ", flush=True)
        for _ in range(3): invoke(runtime, cfg['name'], DATASET[:2])
        print("OK")

        # Test 1: Single text latency
        print("  [1] Single text latency (20 req)...", end=" ", flush=True)
        lat1 = benchmark_latency(runtime, cfg['name'], DATASET[:1], n=20)
        fw_results["tests"]["latency_single"] = lat1
        if "error" in lat1: print(f"ERROR: {lat1['error']}")
        else: print(f"{lat1['mean']:.1f}ms (p95: {lat1['p95']:.1f}ms)")

        # Test 2: Batch latency (5 texts)
        print("  [2] Batch latency 5 texts (20 req)...", end=" ", flush=True)
        lat5 = benchmark_latency(runtime, cfg['name'], DATASET[:5], n=20)
        fw_results["tests"]["latency_batch5"] = lat5
        if "error" in lat5: print(f"ERROR: {lat5['error']}")
        else: print(f"{lat5['mean']:.1f}ms ({lat5['mean']/5:.1f}ms/emb)")

        # Test 3: Full dataset latency
        print(f"  [3] Full dataset ({len(DATASET)} texts, 10 req)...", end=" ", flush=True)
        lat_full = benchmark_latency(runtime, cfg['name'], DATASET, n=10)
        fw_results["tests"]["latency_full_dataset"] = lat_full
        if "error" in lat_full: print(f"ERROR: {lat_full['error']}")
        else: print(f"{lat_full['mean']:.1f}ms ({lat_full['mean']/len(DATASET):.1f}ms/emb)")

        # Test 4: Throughput
        print("  [4] Throughput (15s, batch=10)...", end=" ", flush=True)
        thr = benchmark_throughput(runtime, cfg['name'], DATASET[:10], duration=15)
        fw_results["tests"]["throughput"] = thr
        print(f"{thr['emb_per_sec']:.1f} emb/s ({thr['req_per_sec']:.2f} req/s)")

        # Test 5: Batch size scaling
        print("  [5] Batch size scaling...", end=" ", flush=True)
        batch = benchmark_batch_sizes(runtime, cfg['name'], DATASET[:5], sizes=[1, 2, 5, 10, 16, 32])
        fw_results["tests"]["batch_scaling"] = batch
        print("OK")
        for bs, data in batch.items():
            if "error" in data: print(f"      {bs:2d}: ERROR")
            else: print(f"      {bs:2d}: {data['mean_ms']:6.1f}ms total, {data['per_emb_ms']:.2f}ms/emb")

        results["frameworks"][fw] = fw_results

    # Summary table
    print("\n" + "=" * 70)
    print("RESUMEN COMPARATIVO")
    print("=" * 70)
    print(f"{'Framework':<12} {'Modelo':<35} {'Dim':>5} {'Lat1':>8} {'Lat5':>8} {'Thrput':>10}")
    print(f"{'':12} {'':35} {'':>5} {'(ms)':>8} {'(ms)':>8} {'(emb/s)':>10}")
    print("-" * 70)
    for fw, data in results["frameworks"].items():
        if "error" in data:
            print(f"{fw:<12} {'N/A':<35} {'N/A':>5} {'N/A':>8} {'N/A':>8} {'N/A':>10}")
            continue
        t = data["tests"]
        lat1 = t.get("latency_single", {}).get("mean", 0)
        lat5 = t.get("latency_batch5", {}).get("mean", 0)
        thr = t.get("throughput", {}).get("emb_per_sec", 0)
        print(f"{fw:<12} {data['model'][:35]:<35} {data['dimension']:>5} {lat1:>8.1f} {lat5:>8.1f} {thr:>10.1f}")

    # Save JSON
    with open('benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResultados guardados: benchmark_results.json")

    # Save markdown table
    with open('benchmark_results.md', 'w') as f:
        f.write("# Benchmark Results: Embeddings Inference Frameworks\n\n")
        f.write(f"**GPU:** NVIDIA A10G (ml.g5.xlarge) | **Dataset:** {len(DATASET)} textos | **Date:** {results['timestamp'][:10]}\n\n")
        f.write("## Summary\n\n")
        f.write("| Framework | Model | Dim | Latency 1 (ms) | Latency 5 (ms) | Throughput (emb/s) |\n")
        f.write("|-----------|-------|-----|----------------|----------------|--------------------|\n")
        for fw, data in results["frameworks"].items():
            if "error" in data: continue
            t = data["tests"]
            f.write(f"| {fw} | {data['model'][:30]} | {data['dimension']} | {t.get('latency_single',{}).get('mean',0):.1f} | {t.get('latency_batch5',{}).get('mean',0):.1f} | {t.get('throughput',{}).get('emb_per_sec',0):.1f} |\n")
        f.write("\n## Batch Size Scaling\n\n")
        f.write("| Framework | Batch 1 | Batch 5 | Batch 10 | Batch 16 | Batch 32 |\n")
        f.write("|-----------|---------|---------|----------|----------|----------|\n")
        for fw, data in results["frameworks"].items():
            if "error" in data: continue
            bs = data["tests"].get("batch_scaling", {})
            row = f"| {fw} |"
            for s in [1, 5, 10, 16, 32]:
                if s in bs and "mean_ms" in bs[s]: row += f" {bs[s]['mean_ms']:.1f}ms |"
                else: row += " N/A |"
            f.write(row + "\n")
    print(f"Tabla markdown: benchmark_results.md")
    print("=" * 70)
    return results

if __name__ == "__main__":
    run()
