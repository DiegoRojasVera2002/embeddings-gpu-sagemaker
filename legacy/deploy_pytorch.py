import sagemaker
from sagemaker.huggingface import HuggingFaceModel
import logging
import boto3

# Configuración de Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def deploy_pytorch_model():
    try:
        # Configuración de Rol
        try:
            role = sagemaker.get_execution_role()
        except ValueError:
            iam = boto3.client('iam')
            role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
        
        logger.info(f"Using IAM Role: {role}")

        # Configuración del Modelo (Jina V2 Base ES en PyTorch Container)
        # Usamos versiones soportadas por el SDK y estables
        huggingface_model = HuggingFaceModel(
            role=role,
            transformers_version='4.37.0',
            pytorch_version='2.1.0',
            py_version='py310',
            source_dir='./code',
            entry_point='inference.py',
            env={
                'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es',
                'HF_TASK': 'feature-extraction',
                'HF_TRUST_REMOTE_CODE': 'True',
            }
        )

        endpoint_name = 'jina-v2-es-pytorch'
        instance_type = 'ml.g5.xlarge'

        logger.info(f"Deploying model to endpoint: {endpoint_name} on {instance_type}")
        
        predictor = huggingface_model.deploy(
            initial_instance_count=1,
            instance_type=instance_type,
            endpoint_name=endpoint_name
        )
        
        logger.info(f"Deployment completed successfully. Endpoint: {predictor.endpoint_name}")
        return predictor.endpoint_name

    except Exception as e:
        logger.error(f"Deployment failed: {str(e)}")
        raise

if __name__ == "__main__":
    deploy_pytorch_model()
