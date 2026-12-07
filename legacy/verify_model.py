import boto3
import json

ENDPOINT_NAME = 'jina-embeddings-v2-es-endpoint'

def verify_endpoint_config():
    print("=" * 80)
    print(f"🕵️  AUDITORÍA DEL ENDPOINT: {ENDPOINT_NAME}")
    print("=" * 80)
    
    sm = boto3.client('sagemaker')
    
    try:
        # 1. Obtener el endpoint para saber qué configuración usa
        ep_desc = sm.describe_endpoint(EndpointName=ENDPOINT_NAME)
        config_name = ep_desc['EndpointConfigName']
        print(f"✅ Endpoint activo encontrado.")
        print(f"📋 Configuración asociada: {config_name}")
        
        # 2. Obtener los detalles de esa configuración
        config_desc = sm.describe_endpoint_config(EndpointConfigName=config_name)
        
        # 3. Inspeccionar las variables de entorno del modelo
        variant = config_desc['ProductionVariants'][0]
        env_vars = variant.get('Environment', {})
        
        print("\n⚙️  VARIABLES DE ENTORNO CONFIGURADAS:")
        print("-" * 40)
        
        target_model = env_vars.get('HF_MODEL_ID', 'NO DEFINIDO')
        
        print(f"🔑 HF_MODEL_ID:  {target_model}")
        print(f"🔑 HF_TASK:      {env_vars.get('HF_TASK', 'N/A')}")
        print("-" * 40)
        
        # Veredicto
        if 'jina-embeddings-v2-base-es' in target_model:
            print("\n✅ VERIFICADO: El endpoint está configurado explícitamente para usar Jina V2 ES.")
        else:
            print("\n⚠️ ALERTA: El modelo configurado no coincide con lo esperado.")
            
    except Exception as e:
        print(f"❌ Error al verificar: {e}")

if __name__ == "__main__":
    verify_endpoint_config()
