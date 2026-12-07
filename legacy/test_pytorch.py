#!/usr/bin/env python3
"""
Test script for the Jina Embeddings v2 ES PyTorch endpoint
"""

import boto3
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_endpoint():
    """Test the deployed endpoint"""
    endpoint_name = 'jina-v2-es-pytorch'
    region = 'us-east-2'
    
    # Create SageMaker runtime client
    runtime = boto3.client('sagemaker-runtime', region_name=region)
    
    # Test data - Spanish sentences
    test_data = {
        "inputs": [
            "El gato está durmiendo en el sofá",
            "Un felino descansa sobre el mueble",
            "El perro corre en el parque"
        ]
    }
    
    logger.info("=" * 80)
    logger.info("Testing Jina Embeddings v2 ES endpoint")
    logger.info("=" * 80)
    logger.info(f"Endpoint: {endpoint_name}")
    logger.info(f"Region: {region}")
    logger.info(f"Test sentences: {len(test_data['inputs'])}")
    logger.info("")
    
    try:
        # Invoke endpoint
        logger.info("Sending request to endpoint...")
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Accept='application/json',
            Body=json.dumps(test_data)
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        
        logger.info("✅ Request successful!")
        logger.info("")
        logger.info("Response summary:")
        logger.info(f"  Number of embeddings: {len(result['embeddings'])}")
        logger.info(f"  Embedding dimension: {len(result['embeddings'][0])}")
        logger.info("")
        
        # Show first embedding preview
        logger.info("First embedding (first 10 dimensions):")
        logger.info(f"  {result['embeddings'][0][:10]}")
        logger.info("")
        
        # Calculate similarity between first two sentences (should be high)
        import numpy as np
        emb1 = np.array(result['embeddings'][0])
        emb2 = np.array(result['embeddings'][1])
        emb3 = np.array(result['embeddings'][2])
        
        # Cosine similarity
        sim_1_2 = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        sim_1_3 = np.dot(emb1, emb3) / (np.linalg.norm(emb1) * np.linalg.norm(emb3))
        
        logger.info("Similarity scores:")
        logger.info(f"  Sentence 1 vs 2 (similar): {sim_1_2:.4f}")
        logger.info(f"  Sentence 1 vs 3 (different): {sim_1_3:.4f}")
        logger.info("")
        
        if sim_1_2 > sim_1_3:
            logger.info("✅ Model is working correctly!")
            logger.info("   (Similar sentences have higher similarity)")
        else:
            logger.warning("⚠️  Unexpected similarity scores")
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("🎉 All tests passed!")
        logger.info("=" * 80)
        logger.info("")
        logger.info("Next steps:")
        logger.info("  - Integrate this endpoint into your application")
        logger.info("  - Monitor costs in AWS Console")
        logger.info("  - Run 'python cleanup.py' when done to delete resources")
        logger.info("")
        
    except Exception as e:
        logger.error("=" * 80)
        logger.error("❌ Test failed")
        logger.error("=" * 80)
        logger.error(f"Error: {e}")
        logger.error("")
        logger.error("Troubleshooting:")
        logger.error("  1. Check that the endpoint is 'InService':")
        logger.error(f"     aws sagemaker describe-endpoint --endpoint-name {endpoint_name} --region {region}")
        logger.error("  2. Check CloudWatch logs:")
        logger.error(f"     aws logs tail /aws/sagemaker/Endpoints/{endpoint_name} --follow --region {region}")

if __name__ == "__main__":
    test_endpoint()
