import boto3
import json
import numpy as np
import time

ENDPOINT_NAME = 'jina-v2-es-pytorch'

def get_embeddings_batched(texts, batch_size=32):
    """
    Generates embeddings for a large list of texts by sending them in batches.
    
    Args:
        texts (list): List of strings to process.
        batch_size (int): Batch size.
        
    Returns:
        np.array: Embedding matrix (N, 768)
    """
    runtime = boto3.client('sagemaker-runtime')
    all_embeddings = []
    total = len(texts)
    
    print(f"Starting batch processing of {total} texts...")
    start_time = time.time()
    
    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        print(f"   Processing batch {i//batch_size + 1}/{(total + batch_size - 1)//batch_size} ({len(batch)} texts)...", end="\r")
        
        try:
            response = runtime.invoke_endpoint(
                EndpointName=ENDPOINT_NAME,
                ContentType='application/json',
                Body=json.dumps({'inputs': batch})
            )
            
            result = json.loads(response['Body'].read())
            
            # Robust extraction logic
            batch_embs = result
            if isinstance(result, dict):
                batch_embs = result.get('embeddings', result.get('vectors', result))
            
            # Robust flattening
            clean_batch = []
            for item in batch_embs:
                vec = item
                while isinstance(vec, list) and len(vec) > 0 and isinstance(vec[0], list):
                    vec = vec[0]
                clean_batch.append(vec)
                
            all_embeddings.extend(clean_batch)
            
        except Exception as e:
            print(f"\nError in batch {i}: {e}")
    
    total_time = time.time() - start_time
    print(f"\nProcessing completed in {total_time:.2f} seconds.")
    print(f"Speed: {total/total_time:.1f} texts/second")
    
    return np.array(all_embeddings)

if __name__ == "__main__":
    # Generate dummy sentences
    dummy_texts = [f"This is test sentence number {i} to verify batch processing." for i in range(100)]
    
    embeddings = get_embeddings_batched(dummy_texts, batch_size=50)
    
    print(f"Final matrix shape: {embeddings.shape}")

