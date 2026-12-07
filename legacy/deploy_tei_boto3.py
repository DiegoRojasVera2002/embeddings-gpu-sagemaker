import boto3
import json
import logging
import time
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def deploy_tei():
    """
    Deploys Jina Embeddings v2 using TEI via boto3 directly.
    """
    # AWS Clients
    sm = boto3.client('sagemaker', region_name='us-east-2')
    iam = boto3.client('iam')
    
    # Get IAM Role
    try:
        role_arn = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
        logger.info(f"Role: {role_arn}")
    except Exception as e:
        logger.error(f"Failed to get IAM role: {e}")
        return
    
    # Read custom ECR image URI (SageMaker-compatible TEI)
    with open("ecr_tei_sagemaker.txt", "r") as f:
        image_uri = f.read().strip()
    
    logger.info(f"Using Custom TEI SageMaker Image: {image_uri}")
    
    # Configuration
    endpoint_name = 'jina-v2-es-tei'
    model_name = f'tei-{datetime.now().strftime("%Y-%m-%d-%H-%M-%S-%f")[:-3]}'
    instance_type = 'ml.g5.xlarge'
    
    # Environment variables for TEI
    environment = {
        'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es'
    }
    
    try:
        # 1. Create Model
        logger.info(f"Creating model: {model_name}")
        sm.create_model(
            ModelName=model_name,
            PrimaryContainer={
                'Image': image_uri,
                'Environment': environment
            },
            ExecutionRoleArn=role_arn
        )
        logger.info(f"Model created: {model_name}")
        
        # 2. Create Endpoint Config
        endpoint_config_name = endpoint_name
        logger.info(f"Creating endpoint config: {endpoint_config_name}")
        
        try:
            sm.create_endpoint_config(
                EndpointConfigName=endpoint_config_name,
                ProductionVariants=[{
                    'VariantName': 'AllTraffic',
                    'ModelName': model_name,
                    'InitialInstanceCount': 1,
                    'InstanceType': instance_type,
                    'ContainerStartupHealthCheckTimeoutInSeconds': 600
                }]
            )
            logger.info(f"Endpoint config created: {endpoint_config_name}")
        except sm.exceptions.ResourceInUseException:
            logger.warning(f"Endpoint config {endpoint_config_name} already exists, reusing")
        
        # 3. Create or Update Endpoint
        logger.info(f"Creating endpoint: {endpoint_name}")
        
        try:
            sm.create_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name
            )
            logger.info(f"Endpoint creation started: {endpoint_name}")
        except sm.exceptions.ResourceInUseException:
            logger.info(f"Endpoint {endpoint_name} already exists, updating...")
            sm.update_endpoint(
                EndpointName=endpoint_name,
                EndpointConfigName=endpoint_config_name
            )
        
        # 4. Wait for endpoint
        logger.info("Waiting for endpoint to be in service...")
        waiter = sm.get_waiter('endpoint_in_service')
        waiter.wait(
            EndpointName=endpoint_name,
            WaiterConfig={'Delay': 30, 'MaxAttempts': 60}
        )
        
        logger.info(f"✅ Deployment successful: {endpoint_name}")
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        
        # Try to get more details from CloudWatch
        logger.info("Checking CloudWatch logs for errors...")
        import subprocess
        result = subprocess.run(
            f'aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --since 10m --format short --region us-east-2 2>&1 | tail -50',
            shell=True,
            capture_output=True,
            text=True
        )
        logger.error(f"CloudWatch logs:\n{result.stdout}")

if __name__ == "__main__":
    deploy_tei()
