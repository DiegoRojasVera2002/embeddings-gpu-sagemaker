#!/usr/bin/env python3
"""
Deploy Jina Embeddings v2 ES to SageMaker using PyTorch DLC.
This approach is more stable and battle-tested than TEI.
"""

import boto3
import tarfile
import os
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_model_artifact():
    """Package the inference code into model.tar.gz"""
    logger.info("Creating model artifact...")
    
    tar_file = 'model.tar.gz'
    with tarfile.open(tar_file, 'w:gz') as tar:
        tar.add('code/', arcname='code')
    
    logger.info(f"✅ Created {tar_file}")
    return tar_file

def upload_to_s3(tar_file, bucket, prefix='jina-v2-es-pytorch'):
    """Upload model artifact to S3"""
    logger.info(f"Uploading {tar_file} to S3...")
    
    s3 = boto3.client('s3', region_name='us-east-2')
    key = f'{prefix}/model.tar.gz'
    
    s3.upload_file(tar_file, bucket, key)
    s3_uri = f's3://{bucket}/{key}'
    
    logger.info(f"✅ Uploaded to {s3_uri}")
    return s3_uri

def get_pytorch_dlc_image(region='us-east-2'):
    """Get PyTorch DLC image URI for SageMaker"""
    # PyTorch 2.1.0 with Python 3.10 and GPU support
    # These are public and accessible DLC images
    dlc_images = {
        'us-east-1': '763104351884.dkr.ecr.us-east-1.amazonaws.com/pytorch-inference:2.1.0-gpu-py310',
        'us-east-2': '763104351884.dkr.ecr.us-east-2.amazonaws.com/pytorch-inference:2.1.0-gpu-py310',
        'us-west-2': '763104351884.dkr.ecr.us-west-2.amazonaws.com/pytorch-inference:2.1.0-gpu-py310',
        'eu-west-1': '763104351884.dkr.ecr.eu-west-1.amazonaws.com/pytorch-inference:2.1.0-gpu-py310',
    }
    
    return dlc_images.get(region, dlc_images['us-east-2'])

def deploy_model():
    """Deploy the model to SageMaker"""
    region = 'us-east-2'
    
    # Get AWS resources
    s3 = boto3.client('s3', region_name=region)
    iam = boto3.client('iam')
    sts = boto3.client('sts', region_name=region)
    
    # Get account ID for default bucket name
    account_id = sts.get_caller_identity()['Account']
    bucket = f'sagemaker-{region}-{account_id}'
    
    # Create bucket if it doesn't exist
    try:
        s3.head_bucket(Bucket=bucket)
    except:
        logger.info(f"Creating S3 bucket: {bucket}")
        s3.create_bucket(
            Bucket=bucket,
            CreateBucketConfiguration={'LocationConstraint': region}
        )
    
    role_arn = iam.get_role(RoleName='sagemaker_execution_role')['Role']['Arn']
    
    logger.info(f"IAM Role: {role_arn}")
    logger.info(f"S3 Bucket: {bucket}")
    
    # Create and upload model artifact
    tar_file = create_model_artifact()
    model_data = upload_to_s3(tar_file, bucket)
    
    # Clean up local tar file
    os.remove(tar_file)
    
    # Get Docker image
    image_uri = get_pytorch_dlc_image(region)
    logger.info(f"Using PyTorch DLC: {image_uri}")
    
    # Configuration
    endpoint_name = 'jina-v2-es-pytorch'
    model_name = f'jina-v2-es-{datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}'
    instance_type = 'ml.g5.xlarge'
    
    # Environment variables
    environment = {
        'HF_MODEL_ID': 'jinaai/jina-embeddings-v2-base-es',
        'SAGEMAKER_PROGRAM': 'inference.py',
        'SAGEMAKER_SUBMIT_DIRECTORY': '/opt/ml/model/code',
        'SAGEMAKER_REGION': region
    }
    
    sm = boto3.client('sagemaker', region_name=region)
    
    try:
        # Clean up old resources
        logger.info("Cleaning up old resources...")
        try:
            sm.delete_endpoint(EndpointName=endpoint_name)
            logger.info(f"Deleted old endpoint")
            import time
            time.sleep(5)
        except:
            pass
        
        try:
            sm.delete_endpoint_config(EndpointConfigName=endpoint_name)
            logger.info(f"Deleted old endpoint config")
        except:
            pass
        
        # Create Model
        logger.info(f"Creating SageMaker model: {model_name}")
        sm.create_model(
            ModelName=model_name,
            PrimaryContainer={
                'Image': image_uri,
                'ModelDataUrl': model_data,
                'Environment': environment
            },
            ExecutionRoleArn=role_arn
        )
        logger.info(f"✅ Model created")
        
        # Create Endpoint Config
        logger.info(f"Creating endpoint config...")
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
        logger.info("This will take approximately 10-15 minutes...")
        
        sm.create_endpoint(
            EndpointName=endpoint_name,
            EndpointConfigName=endpoint_name
        )
        
        # Wait for endpoint
        logger.info("Waiting for endpoint to be in service...")
        waiter = sm.get_waiter('endpoint_in_service')
        waiter.wait(
            EndpointName=endpoint_name,
            WaiterConfig={'Delay': 30, 'MaxAttempts': 60}
        )
        
        logger.info("=" * 80)
        logger.info("✅ DEPLOYMENT SUCCESSFUL!")
        logger.info("=" * 80)
        logger.info(f"Endpoint name: {endpoint_name}")
        logger.info(f"Region: {region}")
        logger.info(f"Instance type: {instance_type}")
        logger.info(f"Model: jinaai/jina-embeddings-v2-base-es")
        logger.info("=" * 80)
        logger.info("\nTest the endpoint with:")
        logger.info(f"  python test_pytorch.py")
        logger.info("\nWhen done, clean up with:")
        logger.info(f"  python cleanup.py")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error("❌ DEPLOYMENT FAILED")
        logger.error("=" * 80)
        logger.error(f"Error: {e}")
        
        # Check CloudWatch logs
        logger.info("\nChecking CloudWatch logs...")
        import subprocess
        result = subprocess.run(
            f'aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --since 15m --format short --region {region} 2>&1 | tail -100',
            shell=True,
            capture_output=True,
            text=True
        )
        if result.stdout:
            logger.error(f"\nCloudWatch logs:\n{result.stdout}")

if __name__ == "__main__":
    deploy_model()
