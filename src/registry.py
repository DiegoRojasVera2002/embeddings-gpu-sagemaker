"""
Registry Pattern para modelos de embeddings.
Permite registrar y obtener configuraciones de modelos de forma centralizada.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

class Framework(Enum):
    TEI = "tei"
    TEI_CUSTOM = "tei-custom"
    PYTORCH = "pytorch"

class InferenceMode(Enum):
    REALTIME = "realtime"
    BATCH = "batch"
    SERVERLESS = "serverless"
    ASYNC = "async"

@dataclass
class ModelConfig:
    """Configuración de un modelo de embeddings."""
    id: str
    name: str
    hf_model_id: str
    framework: Framework
    dimension: int
    max_tokens: int = 512
    languages: list[str] = field(default_factory=lambda: ["en"])
    tei_version: str = "1.8.2"
    instance_type: str = "ml.g5.xlarge"
    endpoint_name: Optional[str] = None
    requires_code: bool = False
    code_dir: Optional[str] = None
    entry_point: Optional[str] = None
    custom_image_uri: Optional[str] = None
    env_vars: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.endpoint_name is None:
            self.endpoint_name = f"{self.id}-endpoint"

class ModelRegistry:
    """Registro central de modelos de embeddings."""
    _models: dict[str, ModelConfig] = {}

    @classmethod
    def register(cls, config: ModelConfig) -> ModelConfig:
        """Registra un modelo en el registry."""
        cls._models[config.id] = config
        return config

    @classmethod
    def register_tei(cls, id: str, name: str, hf_model_id: str, dimension: int,
                     max_tokens: int = 512, languages: list[str] = None,
                     tei_version: str = "1.8.2", instance_type: str = "ml.g5.xlarge") -> ModelConfig:
        """Registra un modelo TEI (valores por defecto para TEI)."""
        config = ModelConfig(
            id=id,
            name=name,
            hf_model_id=hf_model_id,
            framework=Framework.TEI,
            dimension=dimension,
            max_tokens=max_tokens,
            languages=languages or ["multilingual"],
            tei_version=tei_version,
            instance_type=instance_type,
            endpoint_name=f"{id}-tei",
        )
        return cls.register(config)

    @classmethod
    def register_pytorch(cls, id: str, name: str, hf_model_id: str, dimension: int,
                         code_dir: str = "./code", entry_point: str = "inference.py",
                         max_tokens: int = 512, languages: list[str] = None,
                         instance_type: str = "ml.g5.xlarge", env_vars: dict = None) -> ModelConfig:
        """Registra un modelo PyTorch (valores por defecto para PyTorch)."""
        default_env = {
            "HF_MODEL_ID": hf_model_id,
            "HF_TASK": "feature-extraction",
            "HF_TRUST_REMOTE_CODE": "True",
        }
        if env_vars:
            default_env.update(env_vars)
        config = ModelConfig(
            id=id,
            name=name,
            hf_model_id=hf_model_id,
            framework=Framework.PYTORCH,
            dimension=dimension,
            max_tokens=max_tokens,
            languages=languages or ["en"],
            requires_code=True,
            code_dir=code_dir,
            entry_point=entry_point,
            instance_type=instance_type,
            endpoint_name=f"{id}-pytorch",
            env_vars=default_env,
        )
        return cls.register(config)

    @classmethod
    def register_tei_custom(cls, id: str, name: str, hf_model_id: str, dimension: int,
                            custom_image_uri: str, max_tokens: int = 512,
                            languages: list[str] = None,
                            instance_type: str = "ml.g5.xlarge") -> ModelConfig:
        """Registra un modelo TEI con imagen Docker custom (ECR)."""
        config = ModelConfig(
            id=id,
            name=name,
            hf_model_id=hf_model_id,
            framework=Framework.TEI_CUSTOM,
            dimension=dimension,
            max_tokens=max_tokens,
            languages=languages or ["multilingual"],
            custom_image_uri=custom_image_uri,
            instance_type=instance_type,
            endpoint_name=f"{id}-tei",
        )
        return cls.register(config)

    @classmethod
    def get(cls, model_id: str) -> ModelConfig:
        """Obtiene la configuración de un modelo."""
        if model_id not in cls._models:
            raise KeyError(f"Modelo '{model_id}' no registrado. Disponibles: {list(cls._models.keys())}")
        return cls._models[model_id]

    @classmethod
    def list(cls) -> list[str]:
        """Lista todos los modelos registrados."""
        return list(cls._models.keys())

    @classmethod
    def all(cls) -> dict[str, ModelConfig]:
        """Retorna todos los modelos registrados."""
        return cls._models.copy()

    @classmethod
    def filter_by_framework(cls, framework: Framework) -> list[ModelConfig]:
        """Filtra modelos por framework."""
        return [m for m in cls._models.values() if m.framework == framework]

# Registro de modelos predefinidos
MODEL_REGISTRY = ModelRegistry()

# TEI Models - solo los campos únicos, el resto es automático
MODEL_REGISTRY.register_tei(
    id="e5-multilingual",
    name="E5 Multilingual Large Instruct",
    hf_model_id="intfloat/multilingual-e5-large-instruct",
    dimension=1024,
)

MODEL_REGISTRY.register_tei(
    id="bge-m3",
    name="BGE M3",
    hf_model_id="BAAI/bge-m3",
    dimension=1024,
    max_tokens=8192,
)

# PyTorch Models - solo los campos únicos
MODEL_REGISTRY.register_pytorch(
    id="jina-v2-es",
    name="Jina Embeddings V2 Spanish",
    hf_model_id="jinaai/jina-embeddings-v2-base-es",
    dimension=768,
    max_tokens=8192,
    languages=["es", "en"],
)

# TEI Custom Models (custom Docker image from ECR)
MODEL_REGISTRY.register_tei_custom(
    id="jina-v2-es-tei",
    name="Jina Embeddings V2 Spanish (TEI)",
    hf_model_id="jinaai/jina-embeddings-v2-base-es",
    dimension=768,
    max_tokens=8192,
    languages=["es", "en"],
    custom_image_uri="<ACCOUNT_ID>.dkr.ecr.us-east-2.amazonaws.com/tei-jina-es:latest",
)
