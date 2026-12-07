"""
Benchmarks - Tests de velocidad y calidad para embeddings.
"""
from __future__ import annotations
import json
import time
import statistics
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import stats
from src.client import EmbeddingsClient
from src.registry import ModelConfig

class BaseBenchmark:
    """Clase base para benchmarks."""
    def __init__(self, output_dir: str = "results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}

    def save(self, name: str):
        """Guarda resultados en JSON y Markdown."""
        json_path = self.output_dir / f"{name}.json"
        md_path = self.output_dir / f"{name}.md"
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        self._save_markdown(md_path)
        print(f"Saved: {json_path}, {md_path}")

    def _save_markdown(self, path: Path):
        """Override en subclases."""
        pass

class SpeedBenchmark(BaseBenchmark):
    """Benchmark de velocidad/throughput."""

    DATASET = [
        "Hola mundo", "Buenos días", "Machine learning es fascinante",
        "Los embeddings capturan semántica", "Python es genial para ML",
        "AWS SageMaker facilita deployments", "La IA está transformando industrias",
        "Vectores densos representan texto", "Inferencia en GPU es rápida",
        "Transformers revolucionaron NLP",
        "El aprendizaje automático permite a las computadoras aprender de datos sin programación explícita.",
        "Los modelos de embeddings convierten texto en vectores numéricos que capturan significado semántico.",
        "Amazon SageMaker permite construir, entrenar y desplegar modelos de machine learning rápidamente.",
        "La optimización de inferencia es crucial para aplicaciones de producción con alta latencia.",
        "Text Embeddings Inference es un servidor optimizado para generar embeddings de texto.",
        "La inteligencia artificial ha crecido exponencialmente impulsada por deep learning.",
        "Los sistemas de búsqueda semántica usan embeddings para encontrar documentos relevantes.",
        "El despliegue de modelos en producción presenta desafíos de recursos y monitoreo.",
    ]

    def run(self, configs: list[ModelConfig], region: str = "us-east-2") -> dict:
        """Ejecuta benchmark de velocidad para múltiples modelos."""
        print("=" * 70)
        print("BENCHMARK: Velocidad")
        print(f"Dataset: {len(self.DATASET)} textos")
        print("=" * 70)

        self.results = {"timestamp": datetime.now().isoformat(), "dataset_size": len(self.DATASET), "models": {}}

        for config in configs:
            print(f"\n[{config.id}] {config.name}")
            client = EmbeddingsClient(config.endpoint_name, region)

            try:
                # Warmup
                print("  Warmup...", end=" ", flush=True)
                for _ in range(3):
                    client.embed(self.DATASET[:2])
                print("OK")

                model_results = {"model": config.hf_model_id, "dimension": config.dimension}

                # Latency tests
                for batch_size in [1, 5, 10]:
                    texts = self.DATASET[:batch_size]
                    latencies = [self._measure_latency(client, texts) for _ in range(20)]
                    model_results[f"latency_batch{batch_size}"] = {
                        "mean": statistics.mean(latencies),
                        "p95": sorted(latencies)[int(len(latencies) * 0.95)],
                    }
                    print(f"  Latency (batch={batch_size}): {model_results[f'latency_batch{batch_size}']['mean']:.1f}ms")

                # Throughput
                model_results["throughput"] = self._measure_throughput(client, self.DATASET[:10], duration=15)
                print(f"  Throughput: {model_results['throughput']['emb_per_sec']:.1f} emb/s")

                # Batch scaling
                model_results["batch_scaling"] = {}
                for bs in [1, 5, 10, 16, 32]:
                    texts = (self.DATASET * 3)[:bs]
                    latencies = [self._measure_latency(client, texts) for _ in range(10)]
                    model_results["batch_scaling"][bs] = {"mean_ms": statistics.mean(latencies), "per_emb_ms": statistics.mean(latencies) / bs}

                self.results["models"][config.id] = model_results
            except Exception as e:
                print(f"  ERROR: {e}")
                self.results["models"][config.id] = {"error": str(e)}

        self._print_summary()
        return self.results

    def _measure_latency(self, client: EmbeddingsClient, texts: list[str]) -> float:
        start = time.perf_counter()
        client.embed(texts)
        return (time.perf_counter() - start) * 1000

    def _measure_throughput(self, client: EmbeddingsClient, texts: list[str], duration: float) -> dict:
        total_emb, total_req, start = 0, 0, time.perf_counter()
        while (time.perf_counter() - start) < duration:
            embs = client.embed(texts)
            total_emb += len(embs)
            total_req += 1
        elapsed = time.perf_counter() - start
        return {"emb_per_sec": total_emb / elapsed, "req_per_sec": total_req / elapsed}

    def _print_summary(self):
        print("\n" + "=" * 70)
        print("RESUMEN")
        print("=" * 70)
        print(f"{'Model':<15} {'Lat1 (ms)':>10} {'Lat5 (ms)':>10} {'Throughput':>12}")
        print("-" * 50)
        for mid, data in self.results["models"].items():
            if "error" in data:
                continue
            lat1 = data.get("latency_batch1", {}).get("mean", 0)
            lat5 = data.get("latency_batch5", {}).get("mean", 0)
            thr = data.get("throughput", {}).get("emb_per_sec", 0)
            print(f"{mid:<15} {lat1:>10.1f} {lat5:>10.1f} {thr:>12.1f}")

    def _save_markdown(self, path: Path):
        with open(path, 'w') as f:
            f.write("# Speed Benchmark Results\n\n")
            f.write(f"**Date:** {self.results['timestamp'][:10]}\n\n")
            f.write("## Summary\n\n| Model | Latency 1 | Latency 5 | Throughput |\n|-------|-----------|-----------|------------|\n")
            for mid, data in self.results["models"].items():
                if "error" in data:
                    continue
                f.write(f"| {mid} | {data.get('latency_batch1',{}).get('mean',0):.1f}ms | {data.get('latency_batch5',{}).get('mean',0):.1f}ms | {data.get('throughput',{}).get('emb_per_sec',0):.1f} emb/s |\n")

class QualityBenchmark(BaseBenchmark):
    """Benchmark de calidad semántica."""

    STS_DATASET = [
        {"text1": "Un hombre está tocando la guitarra", "text2": "Un hombre toca una guitarra", "score": 5.0},
        {"text1": "Una mujer está cocinando", "text2": "Una mujer prepara comida", "score": 4.8},
        {"text1": "El gato duerme en el sofá", "text2": "Un gato está durmiendo en el sillón", "score": 4.9},
        {"text1": "Los niños juegan en el parque", "text2": "Unos niños están jugando en el parque", "score": 5.0},
        {"text1": "Está lloviendo mucho", "text2": "Llueve intensamente", "score": 4.7},
        {"text1": "Un perro corre por el jardín", "text2": "Un animal está en el patio", "score": 3.2},
        {"text1": "El estudiante lee un libro", "text2": "Una persona estudia", "score": 3.5},
        {"text1": "El avión despega del aeropuerto", "text2": "Un vehículo sale de la terminal", "score": 3.0},
        {"text1": "El niño juega fútbol", "text2": "Una persona hace ejercicio", "score": 2.0},
        {"text1": "Un carro rojo está estacionado", "text2": "Hay vehículos en la calle", "score": 1.8},
        {"text1": "El sol brilla intensamente", "text2": "El libro está en la mesa", "score": 0.2},
        {"text1": "María come una manzana", "text2": "El carro necesita gasolina", "score": 0.1},
        {"text1": "El perro ladra fuerte", "text2": "La computadora está encendida", "score": 0.0},
    ]

    CLASSIFICATION_DATA = [
        {"text": "El Real Madrid ganó el partido 3-0", "cat": "deportes"},
        {"text": "Messi anotó dos goles en el clásico", "cat": "deportes"},
        {"text": "Las acciones de Apple subieron un 5%", "cat": "finanzas"},
        {"text": "El banco central aumentó las tasas", "cat": "finanzas"},
        {"text": "Nueva vacuna contra el COVID aprobada", "cat": "salud"},
        {"text": "Descubren nuevo tratamiento para el cáncer", "cat": "salud"},
        {"text": "OpenAI lanza nuevo modelo de lenguaje", "cat": "tech"},
        {"text": "Apple presenta el nuevo iPhone", "cat": "tech"},
    ]

    def run(self, configs: list[ModelConfig], region: str = "us-east-2") -> dict:
        """Ejecuta benchmark de calidad para múltiples modelos."""
        print("=" * 70)
        print("BENCHMARK: Calidad")
        print("=" * 70)

        self.results = {"timestamp": datetime.now().isoformat(), "models": {}}

        for config in configs:
            print(f"\n[{config.id}] {config.name}")
            client = EmbeddingsClient(config.endpoint_name, region)

            try:
                model_results = {"model": config.hf_model_id, "dimension": config.dimension}

                # STS Test
                print("  [1] STS...", end=" ", flush=True)
                sts = self._test_sts(client)
                model_results["sts_spearman"] = sts
                print(f"{sts:.4f}")

                # Classification Test
                print("  [2] Classification...", end=" ", flush=True)
                clf = self._test_classification(client)
                model_results["classification_acc"] = clf
                print(f"{clf:.2f}")

                self.results["models"][config.id] = model_results
            except Exception as e:
                print(f"  ERROR: {e}")
                self.results["models"][config.id] = {"error": str(e)}

        self._print_summary()
        return self.results

    def _test_sts(self, client: EmbeddingsClient) -> float:
        texts1 = [d["text1"] for d in self.STS_DATASET]
        texts2 = [d["text2"] for d in self.STS_DATASET]
        scores_human = [d["score"] for d in self.STS_DATASET]
        emb1 = client.embed(texts1)
        emb2 = client.embed(texts2)
        scores_model = [float(np.dot(emb1[i], emb2[i]) / (np.linalg.norm(emb1[i]) * np.linalg.norm(emb2[i]))) for i in range(len(texts1))]
        correlation, _ = stats.spearmanr(scores_human, scores_model)
        return correlation

    def _test_classification(self, client: EmbeddingsClient) -> float:
        texts = [d["text"] for d in self.CLASSIFICATION_DATA]
        cats = [d["cat"] for d in self.CLASSIFICATION_DATA]
        embs = client.embed(texts)
        unique_cats = list(set(cats))
        centroids = {cat: np.mean([embs[i] for i, c in enumerate(cats) if c == cat], axis=0) for cat in unique_cats}
        correct = sum(1 for i, emb in enumerate(embs) if max(unique_cats, key=lambda c: np.dot(emb, centroids[c])) == cats[i])
        return correct / len(texts)

    def _print_summary(self):
        print("\n" + "=" * 70)
        print("RESUMEN")
        print("=" * 70)
        print(f"{'Model':<15} {'STS Spearman':>15} {'Classification':>15}")
        print("-" * 50)
        for mid, data in self.results["models"].items():
            if "error" in data:
                continue
            print(f"{mid:<15} {data.get('sts_spearman', 0):>15.4f} {data.get('classification_acc', 0):>15.2f}")

    def _save_markdown(self, path: Path):
        with open(path, 'w') as f:
            f.write("# Quality Benchmark Results\n\n")
            f.write(f"**Date:** {self.results['timestamp'][:10]}\n\n")
            f.write("| Model | STS Spearman | Classification Acc |\n|-------|--------------|--------------------|\n")
            for mid, data in self.results["models"].items():
                if "error" in data:
                    continue
                f.write(f"| {mid} | {data.get('sts_spearman', 0):.4f} | {data.get('classification_acc', 0):.2f} |\n")
