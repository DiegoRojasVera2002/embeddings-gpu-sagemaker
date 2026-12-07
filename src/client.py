import os
"""
Client - Cliente para invocar endpoints de embeddings.
"""
from __future__ import annotations
import boto3
import json
import time
import numpy as np
from typing import Union
from urllib.parse import urlparse

class EmbeddingsClient:
    """Cliente para invocar endpoints de embeddings en SageMaker."""

    def __init__(self, endpoint_name: str, region: str = "us-east-2"):
        self.endpoint_name = endpoint_name
        self.region = region
        self._runtime = None

    @property
    def runtime(self):
        if self._runtime is None:
            self._runtime = boto3.client('sagemaker-runtime', region_name=self.region)
        return self._runtime

    def embed(self, texts: Union[str, list[str]], normalize: bool = False) -> np.ndarray:
        """Genera embeddings para los textos dados."""
        if isinstance(texts, str):
            texts = [texts]

        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            Body=json.dumps({"inputs": texts})
        )
        result = json.loads(response['Body'].read())
        embeddings = self._parse_response(result)

        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / norms

        return embeddings

    def _parse_response(self, result: list) -> np.ndarray:
        """Parsea la respuesta del endpoint (maneja diferentes formatos)."""
        embeddings = []
        for item in result:
            # TEI format: [floats] - direct embedding
            if isinstance(item[0], (int, float)):
                embeddings.append(item)
            # Jina format: [[token_embs]] - need mean pooling
            elif isinstance(item[0], list) and isinstance(item[0][0], list):
                token_embs = np.array(item[0])
                embeddings.append(np.mean(token_embs, axis=0).tolist())
            # Nested list
            elif isinstance(item[0], list):
                embeddings.append(item[0])
        return np.array(embeddings)

    def similarity(self, text1: str, text2: str) -> float:
        """Calcula la similitud coseno entre dos textos."""
        embs = self.embed([text1, text2])
        return float(np.dot(embs[0], embs[1]) / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1])))

    def search(self, query: str, documents: list[str], top_k: int = 5) -> list[tuple[int, float, str]]:
        """Busca los documentos más similares a la query."""
        all_texts = [query] + documents
        embs = self.embed(all_texts, normalize=True)
        query_emb = embs[0]
        doc_embs = embs[1:]

        scores = np.dot(doc_embs, query_emb)
        ranked_idx = np.argsort(scores)[::-1][:top_k]

        return [(int(idx), float(scores[idx]), documents[idx]) for idx in ranked_idx]


class AsyncEmbeddingsClient:
    """Cliente para invocar endpoints async de embeddings en SageMaker."""

    def __init__(self, endpoint_name: str, region: str = "us-east-2"):
        self.endpoint_name = endpoint_name
        self.region = region
        self._runtime = None
        self._s3 = None

    @property
    def runtime(self):
        if self._runtime is None:
            self._runtime = boto3.client('sagemaker-runtime', region_name=self.region)
        return self._runtime

    @property
    def s3(self):
        if self._s3 is None:
            self._s3 = boto3.client('s3', region_name=self.region)
        return self._s3

    def invoke(self, texts: Union[str, list[str]]) -> str:
        """Envía request async y retorna el output location (S3 URI)."""
        if isinstance(texts, str):
            texts = [texts]

        # Async requiere subir el payload a S3 primero
        import uuid
        bucket = f"sagemaker-{self.region}-{os.environ['AWS_ACCOUNT_ID']}"
        key = f"async-inference/input/{uuid.uuid4()}.json"
        self.s3.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps({"inputs": texts}).encode(),
            ContentType="application/json",
        )
        input_location = f"s3://{bucket}/{key}"

        response = self.runtime.invoke_endpoint_async(
            EndpointName=self.endpoint_name,
            ContentType="application/json",
            InputLocation=input_location,
        )
        return response['OutputLocation']

    def get_result(self, output_location: str, timeout: int = 300, poll_interval: int = 5) -> np.ndarray:
        """Espera y obtiene el resultado de una invocación async."""
        parsed = urlparse(output_location)
        bucket = parsed.netloc
        key = parsed.path.lstrip('/')

        start = time.time()
        while time.time() - start < timeout:
            try:
                response = self.s3.get_object(Bucket=bucket, Key=key)
                result = json.loads(response['Body'].read())
                return self._parse_response(result)
            except self.s3.exceptions.NoSuchKey:
                time.sleep(poll_interval)

        raise TimeoutError(f"Resultado no disponible después de {timeout}s: {output_location}")

    def embed(self, texts: Union[str, list[str]], timeout: int = 300) -> np.ndarray:
        """Genera embeddings (envía y espera resultado)."""
        output_location = self.invoke(texts)
        print(f"  Request enviado. Esperando resultado...")
        print(f"  Output: {output_location}")
        return self.get_result(output_location, timeout=timeout)

    def _parse_response(self, result: list) -> np.ndarray:
        """Parsea la respuesta (misma lógica que EmbeddingsClient)."""
        embeddings = []
        for item in result:
            if isinstance(item[0], (int, float)):
                embeddings.append(item)
            elif isinstance(item[0], list) and isinstance(item[0][0], list):
                token_embs = np.array(item[0])
                embeddings.append(np.mean(token_embs, axis=0).tolist())
            elif isinstance(item[0], list):
                embeddings.append(item[0])
        return np.array(embeddings)
