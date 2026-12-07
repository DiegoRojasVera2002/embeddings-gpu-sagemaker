#!/usr/bin/env python3
"""
Deploy Jina Embeddings v2 ES using official HuggingFace TEI DLC.
This uses the OFFICIAL approach from HuggingFace documentation.
"""

import boto3
import logging
from datetime import datetime
import subprocess

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_tei_dlc_image():
    """
    Get the official TEI DLC image using awscli.
    This approach is more reliable than hardcoding URIs.
    """
    # For us-east-2, the account ID for DLC is 763104351884
    account_id = "763104351884"
    region = "us-east-2"
    
    # Try different possible image names
    possible_images = [
        f"{account_id}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-tei-inference:1.5.0-tei1.5.0-gpu-py310-cu122-ubuntu22.04",
        f"{account_id}.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-tei-inference:1.4.0-tei1.4.0-gpu-py310-cu122-ubuntu22.04",
        f"{account_id}.dkr.ecr.{region}.amazonaws.com/huggingface-tei:1.4-gpu",
        f"{account_id}.dkr.ecr.{region}.amazonaws.com/huggingface-tei:latest-gpu",
    ]
    
    for image in possible_images:
        logger.info(f"Trying image: {image}")
        try:
            # Try to describe the image
            result = subprocess.run(
                f"aws ecr describe-images --registry-id {account_id} --repository-name {image.split('/')[-1].split(':')[0]} --image-ids imageTag={image.split(':')[-1]} --region {region}",
                shell=True,
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                logger.info(f"✅ Found valid image: {image}")
                return image
        except:
            continue
    
    # Return default if nothing works
    return possible_images[1]

def deploy():
    region = 'us-east-2'
    
    # Get AWS resources
    iam = boto3.client('iam')
    sm = boto3.client('sagemaker', region_name=region)
    
    role_arn = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
    logger.info(f"IAM Role: {role_arn}")
    
    # Get TEI image
    image_uri = get_tei_dlc_image()
    logger.info(f"Using TEI DLC: {image_uri}")
    
    # Configuration
    endpoint_name = 'jina-v2-es-tei'
    model_name = f'tei-dlc-{datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}'
    instance_type = 'ml.g5.xlarge'
    
    # Environment - only HF_MODEL_ID as per official docs
    environment = {
        'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es',
    }
    
    try:
        # Clean up
        logger.info("Cleaning up old resources...")
        try:
            sm.delete_endpoint(EndpointName=endpoint_name)
            import time
            time.sleep(5)
        except:
            pass
        
        try:
            sm.delete_endpoint_config(EndpointConfigName=endpoint_name)
        except:
            pass
        
        # Create Model
        logger.info(f"Creating model: {model_name}")
        sm.create_model(
            ModelName=model_name,
            PrimaryContainer={
                'Image': image_uri,
                'Environment': environment
            },
            ExecutionRoleArn=role_arn
        )
        logger.info(f"✅ Model created")
        
        # Create Endpoint Config
        sm.create_endpoint_config(
            EndpointConfigName=endpoint_name,
            ProductionVariants=[{
                'VariantName': 'AllTraffic',
                'ModelName': model_name,
                'InitialInstanceCount': 1,
                'InstanceType': instance_type,
                'ContainerStartupHealthCheckTimeoutInSeconds': 900
            }]
        )
        logger.info(f"✅ Endpoint config created")
        
        # Create Endpoint
        logger.info(f"Creating endpoint: {endpoint_name}")
        logger.info("This will take ~10-15 minutes...")
        
        sm.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_name
        )
        
        # Wait
        logger.info("Waiting for endpoint...")
        waiter = sm.get_waiter('endpoint_in_service')
        waiter.wait(
            EndpointName=endpoint_name,
            WaiterConfig={'Delay': 30, 'MaxAttempts': 60}
        )
        
        logger.info("=" * 80)
        logger.info("✅ DEPLOYMENT SUCCESSFUL WITH TEI!")
        logger.info("=" * 80)
        logger.info(f"Endpoint: {endpoint_name}")
        logger.info(f"Model: jinaai/jina-embeddings-v2-base-es")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error("❌ DEPLOYMENT FAILED")
        logger.error("=" * 80)
        logger.error(f"Error: {e}")
        
        # Check logs
        logger.info("\nCloudWatch logs:")
        result = subprocess.run(
            f'aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --since 15m --format short --region {region} 2>&1 | tail -50',
            shell=True,
            capture_output=True,
            text=True
        )
        if result.stdout:
            logger.error(result.stdout)

if __name__ == "__main__":
    deploy()
