"""Embeddings GPU - Framework para deploy y benchmark de modelos de embeddings en SageMaker."""
from src.registry import ModelRegistry, MODEL_REGISTRY
from src.deployer import Deployer
from src.benchmarks import SpeedBenchmark, QualityBenchmark
from src.client import EmbeddingsClient

__all__ = ["ModelRegistry", "MODEL_REGISTRY", "Deployer", "SpeedBenchmark", "QualityBenchmark", "EmbeddingsClient"]
