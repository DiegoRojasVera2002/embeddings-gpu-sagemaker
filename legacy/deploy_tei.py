import sagemaker
from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri
import logging
import boto3
import sys
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def deploy_tei():
    """
    Deploys the Jina Embeddings v2 model using the official Hugging Face TEI DLC.
    """
    try:
        # IAM Role
        try:
            role = sagemaker.get_execution_role()
        except ValueError:
            iam = boto3.client('iam')
            role = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
        
        logger.info(f"Role: {role}")

        # Retrieve Image URI
        # STRATEGY: Use manual ECR image (TEI 1.5) because official DLC (TEI 1.4) crashes with Jina V2
        ecr_file = "ecr_image_uri.txt"
        if os.path.exists(ecr_file):
            with open(ecr_file, "r") as f:
                image_uri = f.read().strip()
            logger.info(f"Using Custom ECR Image: {image_uri}")
        else:
            # Fallback to DLC if setup_ecr.sh wasn't run (unlikely to work based on previous attempts)
            logger.warning("ecr_image_uri.txt not found. Falling back to official DLC (May fail).")
            image_uri = get_huggingface_llm_image_uri("huggingface-tei", version="1.5.0")
            
        logger.info(f"Image URI: {image_uri}")

        # Endpoint Configuration
        endpoint_name = 'jina-v2-es-tei'
        instance_type = 'ml.g5.xlarge'
        
        # TEI Environment Variables
        # Based on official Hugging Face documentation
        env_config = {
            'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es'
        }

        # Model Definition
        model = HuggingFaceModel(
            role=role,
            image_uri=image_uri,
            env=env_config
        )

        logger.info(f"Deploying to {endpoint_name}...")
        
        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=instance_type,
            endpoint_name=endpoint_name,
            container_startup_health_check_timeout=600
        )
        
        logger.info(f"Deployment successful: {predictor.endpoint_name}")
        return predictor.endpoint_name

    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    deploy_tei()
