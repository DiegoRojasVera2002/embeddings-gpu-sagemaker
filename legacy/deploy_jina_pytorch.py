"""
Script para desplegar Jina Embeddings v4 en Amazon SageMaker

Este script:
1. Configura el rol IAM necesario
2. Crea un modelo HuggingFace con el código de inferencia personalizado
3. Despliega el modelo en un endpoint de SageMaker

Uso:
    python deploy.py
"""

import sagemaker
import boto3
from sagemaker.huggingface import HuggingFaceModel
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer

def main():
    print("=" * 80)
    print("🚀 DESPLIEGUE DE JINA EMBEDDINGS V4 EN SAGEMAKER")
    print("=" * 80)
    
    # ========================================
    # 1. CONFIGURACIÓN AWS
    # ========================================
    print("\n📋 Paso 1: Configurando credenciales AWS...")
    
    try:
        # Intenta obtener el rol desde el entorno de SageMaker
        role = sagemaker.get_execution_role()
        print(f"✅ Rol obtenido desde SageMaker Studio/Notebook")
    except ValueError:
        # Si no está en SageMaker, intenta obtener un rol específico
        print("⚠️  No estás en un entorno SageMaker, buscando rol IAM...")
        iam = boto3.client('iam')
        try:
            role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
            print(f"✅ Rol encontrado: sagemaker_execution_role")
        except Exception as e:
            print(f"❌ Error: No se encontró el rol 'sagemaker_execution_role'")
            print(f"   Crea un rol en IAM con permisos de SageMaker o especifica uno manualmente.")
            print(f"   Error: {e}")
            return
    
    print(f"📝 Rol IAM: {role}")
    
    # ========================================
    # 2. CREAR MODELO HUGGINGFACE
    # ========================================
    print("\n📦 Paso 2: Creando modelo HuggingFace (Jina V2 ES)...")
    
    huggingface_model = HuggingFaceModel(
        role=role,
        transformers_version='4.37.0',  # Versión estable para V2
        pytorch_version='2.1.0',
        py_version='py310',
        source_dir='./code',
        entry_point='inference.py',
        env={
            'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es',  # El modelo que pediste
            'HF_TASK': 'feature-extraction',
            'HF_TRUST_REMOTE_CODE': 'True',
        }
    )
    
    print("✅ Modelo creado exitosamente")
    
    # ========================================
    # 3. CONFIGURACIÓN DE DEPLOYMENT
    # ========================================
    print("\n⚙️  Paso 3: Configurando deployment...")
    
    endpoint_name = 'jina-embeddings-v2-es-endpoint'  # Nombre actualizado
    instance_type = 'ml.g5.xlarge'  # GPU A10G con 24GB VRAM
    instance_count = 1
    
    print(f"📌 Endpoint name: {endpoint_name}")
    print(f"💻 Instance type: {instance_type}")
    print(f"🔢 Instance count: {instance_count}")
    print(f"💰 Costo estimado: ~$1.01/hora")
    
    # ========================================
    # 4. DESPLEGAR ENDPOINT
    # ========================================
    print("\n🚀 Paso 4: Desplegando modelo...")
    print("⏰ Esto tomará aproximadamente 10-15 minutos...")
    print("💡 Puedes monitorear el progreso en la consola de AWS SageMaker")
    print("")
    
    try:
        predictor = huggingface_model.deploy(
            initial_instance_count=instance_count,
            instance_type=instance_type,
            endpoint_name=endpoint_name,
            serializer=JSONSerializer(),
            deserializer=JSONDeserializer()
        )
        
        print("\n" + "=" * 80)
        print("✅ ¡DEPLOYMENT EXITOSO!")
        print("=" * 80)
        print(f"📌 Endpoint name: {predictor.endpoint_name}")
        print(f"🌐 Region: {boto3.Session().region_name}")
        print(f"\n📝 Próximos pasos:")
        print(f"   1. Ejecuta 'python test.py' para probar el endpoint")
        print(f"   2. Cuando termines, ejecuta 'python cleanup.py' para eliminar recursos")
        print(f"\n⚠️  IMPORTANTE: El endpoint seguirá cobrando hasta que lo elimines!")
        print("=" * 80)
        
    except Exception as e:
        print("\n" + "=" * 80)
        print("❌ ERROR EN DEPLOYMENT")
        print("=" * 80)
        print(f"Error: {e}")
        print(f"\nPosibles soluciones:")
        print(f"  1. Verifica que el rol IAM tenga permisos de SageMaker")
        print(f"  2. Verifica tu cuota de instancias GPU en SageMaker")
        print(f"  3. Verifica que el nombre del endpoint no exista ya")
        print("=" * 80)


if __name__ == "__main__":
    main()
