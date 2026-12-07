#!/usr/bin/env python3
"""
Deploy Jina Embeddings v2 ES to Amazon SageMaker using Custom TEI Image
with pre-downloaded model to avoid "relative URL without a base" error
"""

import boto3
import sagemaker

print("=" * 80)
print("DEPLOYMENT: Jina Embeddings v2 ES con TEI (Pre-downloaded Model)")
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

# 2. Configure Custom ECR Image
print("\n📦 Paso 2: Configurando imagen custom...")

REGION = "us-east-2"
ACCOUNT_ID = boto3.client('sts').get_caller_identity()['Account']
image_uri = f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/tei-jina-predownload:1.5-spanish"

print(f"✅ Imagen Custom TEI: {image_uri}")

# 3. Create Model
print("\n⚙️  Paso 3: Creando modelo SageMaker...")

instance_type = "ml.g5.xlarge"
model_name = "jina-v2-es-tei-predownload"

sm_client = boto3.client('sagemaker', region_name=REGION)

# Create model
try:
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            'Image': image_uri,
            'Mode': 'SingleModel',
        },
        ExecutionRoleArn=role
    )
    print(f"✅ Modelo '{model_name}' creado")
except sm_client.exceptions.ResourceInUse:
    print(f"⚠️  Modelo '{model_name}' ya existe, eliminando y recreando...")
    sm_client.delete_model(ModelName=model_name)
    sm_client.create_model(
        ModelName=model_name,
        PrimaryContainer={
            'Image': image_uri,
            'Mode': 'SingleModel',
        },
        ExecutionRoleArn=role
    )
    print(f"✅ Modelo '{model_name}' recreado")

# 4. Create Endpoint Configuration
print("\n⚙️  Paso 4: Creando configuración de endpoint...")

endpoint_config_name = f"{model_name}-config"

try:
    sm_client.create_endpoint_config(
        EndpointConfigName=endpoint_config_name,
        ProductionVariants=[{
            'VariantName': 'AllTraffic',
            'ModelName': model_name,
            'InitialInstanceCount': 1,
            'InstanceType': instance_type,
            'InitialVariantWeight': 1.0
        }]
    )
    print(f"✅ Configuración '{endpoint_config_name}' creada")
except sm_client.exceptions.ResourceInUse:
    print(f"⚠️  Configuración '{endpoint_config_name}' ya existe, usando existente...")

# 5. Deploy Endpoint
print("\n🚀 Paso 5: Desplegando endpoint...")
print("⏰ Esto tomará aproximadamente 5-10 minutos...")
print("💡 Puedes monitorear en la consola de AWS SageMaker\n")

endpoint_name = 'jina-v2-es-tei-predownload'

try:
    sm_client.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=endpoint_config_name
    )
    print(f"✅ Endpoint '{endpoint_name}' creándose...")
except sm_client.exceptions.ResourceInUse:
    print(f"⚠️  Endpoint '{endpoint_name}' ya existe, actualizando...")
    sm_client.update_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=endpoint_config_name
    )

# Wait for endpoint to be in service
print("\n⏳ Esperando a que el endpoint esté en servicio...")
waiter = sm_client.get_waiter('endpoint_in_service')

try:
    waiter.wait(
        EndpointName=endpoint_name,
        WaiterConfig={
            'Delay': 30,
            'MaxAttempts': 60
        }
    )
    
    print("\n" + "=" * 80)
    print("✅ ¡DEPLOYMENT EXITOSO!")
    print("=" * 80)
    print(f"📌 Endpoint name: {endpoint_name}")
    print(f"🌐 Region: {REGION}")
    print(f"💻 Instance: {instance_type}")
    print(f"🤖 Modelo: jinaai/jina-embeddings-v2-base-es (pre-downloaded)")
    print(f"🐳 Imagen: {image_uri}")
    print("=" * 80)
    
    # Test the endpoint
    print("\n🧪 Probando endpoint...")
    
    runtime_client = boto3.client('sagemaker-runtime', region_name=REGION)
    
    import json
    
    test_payload = {
        "inputs": "El gato está durmiendo en el sofá"
    }
    
    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=json.dumps(test_payload)
    )
    
    result = json.loads(response['Body'].read().decode())
    
    print(f"✅ Embedding generado exitosamente")
    print(f"   Dimensión: {len(result[0])}")
    print(f"   Primeros 5 elementos: {result[0][:5]}")
    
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
        f'aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --since 15m --format short --region {REGION} 2>&1 | tail -100',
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
