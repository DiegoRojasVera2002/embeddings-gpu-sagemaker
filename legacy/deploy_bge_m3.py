#!/usr/bin/env python3
"""
Deploy BAAI/bge-m3 to Amazon SageMaker using TEI
- 568M params, 100+ idiomas, dim 1024, contexto 8192
"""
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri

print("=" * 70)
print("DEPLOYMENT: BGE-M3 con TEI")
print("=" * 70)

MODEL_ID = "BAAI/bge-m3"
INSTANCE_TYPE = "ml.g5.xlarge"
TEI_VERSION = "1.8.2"
ENDPOINT_NAME = "bge-m3-tei"
REGION = "us-east-2"

print(f"\n[1/4] Configurando IAM Role...")
try:
    role = sagemaker.get_execution_role()
except ValueError:
    iam = boto3.client('iam', region_name=REGION)
    role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
print(f"  Rol: {role}")

print(f"\n[2/4] Obteniendo imagen TEI...")
image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=TEI_VERSION)
print(f"  Imagen: {image_uri}")

print(f"\n[3/4] Configurando modelo...")
print(f"  Modelo: {MODEL_ID}")
print(f"  Instancia: {INSTANCE_TYPE}")
print(f"  TEI: {TEI_VERSION}")

boto_session = boto3.Session(region_name=REGION)
sagemaker_session = sagemaker.Session(boto_session=boto_session)

model = HuggingFaceModel(
    role=role,
    image_uri=image_uri,
    env={'HF_MODEL_ID': MODEL_ID},
    sagemaker_session=sagemaker_session,
)

print(f"\n[4/4] Desplegando endpoint...")
print(f"  Nombre: {ENDPOINT_NAME}")

try:
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=INSTANCE_TYPE,
        endpoint_name=ENDPOINT_NAME,
    )
    print("\n" + "=" * 70)
    print("DEPLOYMENT EXITOSO!")
    print("=" * 70)
    print(f"  Endpoint: {ENDPOINT_NAME}")

    # Test
    result = predictor.predict({"inputs": ["Hola mundo", "Hello world"]})
    print(f"  Test OK - Embeddings: {len(result)}, Dim: {len(result[0])}")
    print("=" * 70)
except Exception as e:
    print(f"\nERROR: {e}")
    raise
