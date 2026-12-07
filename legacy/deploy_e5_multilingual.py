#!/usr/bin/env python3
"""
Deploy intfloat/multilingual-e5-large-instruct to Amazon SageMaker using TEI
Este modelo ES compatible con TEI GPU (arquitectura estandar)

Modelo: https://huggingface.co/intfloat/multilingual-e5-large-instruct
- 560M parametros
- 100+ idiomas (incluyendo espanol)
- Dimension: 1024
- Contexto: 512 tokens

Basado en snippet oficial de HuggingFace:
https://huggingface.co/intfloat/multilingual-e5-large-instruct
"""

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri

print("=" * 80)
print("DEPLOYMENT: Multilingual E5 Large Instruct con TEI")
print("=" * 80)

# Configuracion - siguiendo snippet oficial de HuggingFace
MODEL_ID = "intfloat/multilingual-e5-large-instruct"
INSTANCE_TYPE = "ml.g5.xlarge"  # Mas economico, suficiente para 560M params
TEI_VERSION = "1.8.2"  # Version del snippet oficial
ENDPOINT_NAME = "e5-multilingual-large-tei"
REGION = "us-east-2"

# 1. Setup - IAM Role
print("\n[1/4] Configurando IAM Role...")
try:
    role = sagemaker.get_execution_role()
    print(f"  Rol obtenido desde SageMaker: {role}")
except ValueError:
    iam = boto3.client('iam', region_name=REGION)
    role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
    print(f"  Rol obtenido desde IAM: {role}")

# 2. Obtener imagen TEI - usando version del snippet oficial
print("\n[2/4] Obteniendo imagen TEI DLC...")

image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=TEI_VERSION)
print(f"  Imagen TEI: {image_uri}")

# 3. Configurar modelo
print("\n[3/4] Configurando modelo...")

config = {
    'HF_MODEL_ID': MODEL_ID,
}

print(f"  Modelo: {MODEL_ID}")
print(f"  Instancia: {INSTANCE_TYPE}")
print(f"  Region: {REGION}")
print(f"  TEI Version: {TEI_VERSION}")
print(f"  Costo estimado: ~$1.01/hora")

# Crear session con region especifica
boto_session = boto3.Session(region_name=REGION)
sagemaker_session = sagemaker.Session(boto_session=boto_session)

# Crear HuggingFaceModel
emb_model = HuggingFaceModel(
    role=role,
    image_uri=image_uri,
    env=config,
    sagemaker_session=sagemaker_session,
)

print("  HuggingFaceModel creado")

# 4. Deploy
print("\n[4/4] Desplegando endpoint...")
print("  Esto puede tardar 5-10 minutos...")
print("  Puedes monitorear en AWS Console > SageMaker > Endpoints\n")

try:
    # Deploy model to endpoint
    predictor = emb_model.deploy(
        initial_instance_count=1,
        instance_type=INSTANCE_TYPE,
        endpoint_name=ENDPOINT_NAME,
    )

    print("\n" + "=" * 80)
    print("DEPLOYMENT EXITOSO!")
    print("=" * 80)
    print(f"  Endpoint: {predictor.endpoint_name}")
    print(f"  Region: {REGION}")
    print(f"  Instance: {INSTANCE_TYPE}")
    print(f"  Modelo: {MODEL_ID}")
    print("=" * 80)

    # Test del endpoint
    print("\nProbando endpoint...")

    # E5-instruct requiere prefijo "query:" o "passage:" para mejor rendimiento
    # Ver: https://huggingface.co/intfloat/multilingual-e5-large-instruct
    test_data = {
        "inputs": [
            "query: Como esta el clima hoy?",
            "query: What is the weather like today?",
            "passage: El clima esta soleado y calido, perfecto para salir a pasear.",
        ]
    }

    result = predictor.predict(data=test_data)

    print(f"  Embeddings generados exitosamente")
    print(f"  Cantidad: {len(result)}")
    if result and len(result) > 0:
        print(f"  Dimension: {len(result[0])}")
        print(f"  Primeros 5 valores: {result[0][:5]}")

    print("\n" + "=" * 80)
    print("Proximos pasos:")
    print("  1. Usa test.py para probar mas inputs:")
    print(f"     python test.py {ENDPOINT_NAME}")
    print("  2. Para eliminar el endpoint:")
    print(f"     python cleanup.py")
    print("\nIMPORTANTE: El endpoint cobra ~$1.52/hora mientras este activo")
    print("=" * 80)

except Exception as e:
    print("\n" + "=" * 80)
    print("ERROR EN DEPLOYMENT")
    print("=" * 80)
    print(f"Error: {e}")

    # Intentar obtener logs de CloudWatch
    print("\nObteniendo logs de CloudWatch...")
    import time
    time.sleep(5)

    import subprocess
    result = subprocess.run(
        f'aws logs tail /aws/sagemaker/Endpoints/{ENDPOINT_NAME} --since 15m --format short --region {REGION} 2>&1 | tail -50',
        shell=True,
        capture_output=True,
        text=True
    )

    if result.stdout:
        print("\nCloudWatch Logs:")
        print(result.stdout)

    print("\nPosibles soluciones:")
    print("  1. Verificar permisos del rol IAM")
    print("  2. Verificar cuota de instancias GPU en AWS")
    print("  3. Revisar logs de CloudWatch")
    print("=" * 80)
    raise
