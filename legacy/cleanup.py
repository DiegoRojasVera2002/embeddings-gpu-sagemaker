"""
Script para eliminar el endpoint de Jina Embeddings v4 en SageMaker

IMPORTANTE: Este script elimina todos los recursos creados durante el deployment
para evitar cargos continuos en tu cuenta de AWS.

Recursos que elimina:
1. Endpoint (el servicio activo)
2. Endpoint Configuration
3. Model

Uso:
    python cleanup.py
"""

import boto3
import sys

import boto3
import sys

# List of target endpoints to clean up
TARGET_ENDPOINTS = [
    'jina-embeddings-v2-es-endpoint',
    'jina-v2-es-pytorch',
    'jina-v2-es-tei',
    'jina-v2-es-tei-predownload',
    'e5-multilingual-large-tei',
]

def cleanup():
    """Removes endpoints and associated resources."""
    print("-" * 80)
    print("RESOURCE CLEANUP")
    print("-" * 80)
    
    sm_client = boto3.client('sagemaker')
    
    # List active endpoints first
    try:
        # 1. Clean Endpoints
        active_eps = sm_client.list_endpoints()['Endpoints']
        active_names = [e['EndpointName'] for e in active_eps]
        
        to_delete_eps = [name for name in TARGET_ENDPOINTS if name in active_names]
        
        if to_delete_eps:
            print(f"Active endpoints to delete: {to_delete_eps}")
            confirm = input("Proceed with endpoint deletion? (yes/no): ").strip().lower()
            if confirm in ['yes', 'y']:
                for ep in to_delete_eps:
                    sm_client.delete_endpoint(EndpointName=ep)
                    print(f" - Endpoint {ep} deleted.")

        # 2. Clean Orphaned Configs
        print("\nChecking for orphaned configurations...")
        for name in TARGET_ENDPOINTS:
            try:
                sm_client.delete_endpoint_config(EndpointConfigName=name)
                print(f" - Config {name} deleted.")
            except Exception:
                pass # Config doesn't exist, ignore

        print("\nCleanup completed.")
        
    except Exception as e:
        print(f"Error during cleanup: {e}")
        sys.exit(1)

if __name__ == "__main__":
    cleanup()



def list_endpoints():
    """Lista todos los endpoints activos (útil para debugging)"""
    print("\n📋 Endpoints activos en tu cuenta:")
    print("-" * 80)
    
    sm_client = boto3.client('sagemaker')
    
    try:
        response = sm_client.list_endpoints(
            SortBy='CreationTime',
            SortOrder='Descending',
            MaxResults=100
        )
        
        if not response['Endpoints']:
            print("   (No hay endpoints activos)")
        else:
            for ep in response['Endpoints']:
                status_icon = "🟢" if ep['EndpointStatus'] == 'InService' else "🟡"
                print(f"   {status_icon} {ep['EndpointName']}")
                print(f"      Status: {ep['EndpointStatus']}")
                print(f"      Created: {ep['CreationTime']}")
                print()
        
    except Exception as e:
        print(f"   Error al listar endpoints: {e}")


if __name__ == "__main__":
    # Mostrar endpoints activos primero
    list_endpoints()
    
    # Ejecutar limpieza
    cleanup()
