#!/usr/bin/env python3
"""
Deploy Jina Embeddings v2 ES to Amazon SageMaker using TEI
Following official Hugging Face documentation:
https://huggingface.co/docs/sagemaker/inference-embeddings
"""

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri

print("=" * 80)
print("DEPLOYMENT: Jina Embeddings v2 ES con TEI")
print("=" * 80)

# 1. Setup - IAM Role
print("\n📋 Paso 1: Configurando IAM Role...")
try:
    role = sagemaker.get_execution_role()
    print(f"✅ Rol obtenido desde SageMaker: {role}")
except ValueError:
    iam = boto3.client('iam')
    role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
    print(f"✅ Rol obtenido desde IAM: {role}")

# 2. Retrieve TEI Container
print("\n📦 Paso 2: Obteniendo imagen TEI DLC...")

instance_type = "ml.g5.xlarge"

# Helper function from documentation
def get_image_uri(instance_type):
    """Retrieve TEI image URI based on instance type"""
    key = "huggingface-tei" if instance_type.startswith("ml.g") or instance_type.startswith("ml.p") else "huggingface-tei-cpu"
    return get_huggingface_llm_image_uri(key, version="1.4.0")

image_uri = get_image_uri(instance_type)
print(f"✅ Imagen TEI: {image_uri}")

# 3. Configure Model
print("\n⚙️  Paso 3: Configurando modelo...")

# Model configuration - Solo HF_MODEL_ID como indica la documentación
# Testing with English model first to verify TEI works
config = {
    'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-en',  # Changed from -es to -en for testing
}

print(f"Modelo: {config['HF_MODEL_ID']}")
print(f"Tipo de instancia: {instance_type}")
print(f"Costo estimado: ~$1.408/hora")

# Create HuggingFaceModel
emb_model = HuggingFaceModel(
    role=role,
    image_uri=image_uri,
    env=config
)

print("✅ HuggingFaceModel creado")

# 4. Deploy
print("\n🚀 Paso 4: Desplegando endpoint...")
print("⏰ Esto tomará aproximadamente 5-10 minutos...")
print("💡 Puedes monitorear en la consola de AWS SageMaker\n")

endpoint_name = 'jina-v2-en-tei-test'  # Different name for English test

try:
    # Deploy model to endpoint
    emb = emb_model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
    )
    
    print("\n" + "=" * 80)
    print("✅ ¡DEPLOYMENT EXITOSO!")
    print("=" * 80)
    print(f"📌 Endpoint name: {emb.endpoint_name}")
    print(f"🌐 Region: {boto3.Session().region_name}")
    print(f"💻 Instance: {instance_type}")
    print(f"🤖 Modelo: jinaai/jina-embeddings-v2-base-es")
    print("=" * 80)
    
    # Test the endpoint
    print("\n🧪 Probando endpoint...")
    data = {
        "inputs": "El gato está durmiendo en el sofá",
    }
    
    res = emb.predict(data=data)
    
    print(f"✅ Embedding generado exitosamente")
    print(f"   Dimensión: {len(res[0])}")
    print(f"   Primeros 5 elementos: {res[0][:5]}")
    
    print("\n" + "=" * 80)
    print("📝 Próximos pasos:")
    print("   1. Prueba más inputs con el endpoint")
    print("   2. Monitorea métricas en CloudWatch")
    print("   3. Cuando termines: ejecuta cleanup para eliminar recursos")
    print("\n⚠️  IMPORTANTE: El endpoint seguirá cobrando hasta que lo elimines")
    print("=" * 80)
    
except Exception as e:
    print("\n" + "=" * 80)
    print("❌ ERROR EN DEPLOYMENT")
    print("=" * 80)
    print(f"Error: {e}")
    print("\n📋 Verificando CloudWatch logs...")
    
    # Get logs for debugging
    import subprocess
    import time
    
    # Wait a bit for logs to be available
    time.sleep(5)
    
    result = subprocess.run(
        f'aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --since 15m --format short --region us-east-2 2>&1 | tail -100',
        shell=True,
        capture_output=True,
        text=True
    )
    
    if result.stdout:
        print("\n📄 CloudWatch Logs (últimas 100 líneas):")
        print(result.stdout)
    
    print("\n💡 Posibles soluciones:")
    print("  1. Verifica que el rol IAM tenga permisos completos de SageMaker")
    print("  2. Verifica tu cuota de instancias GPU en AWS")
    print("  3. Revisa los logs de CloudWatch arriba para más detalles")
    print("=" * 80)
    raise
