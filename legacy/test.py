import boto3
import json
import numpy as np
import sys

# Target endpoint (can be modified or passed as arg)
ENDPOINT_NAME = 'jina-v2-es-pytorch'

def invoke_endpoint(sentences, endpoint_name):
    """Invokes the SageMaker endpoint with the given sentences."""
    runtime = boto3.client('sagemaker-runtime')
    
    payload = {'inputs': sentences}
    
    print(f"Sending {len(sentences)} sentences to {endpoint_name}...")
    
    try:
        response = runtime.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps(payload)
        )
        
        result = json.loads(response['Body'].read())
        
        # Handle different response formats
        if isinstance(result, list):
            return result
        elif isinstance(result, dict):
            if 'embeddings' in result:
                return result['embeddings']
            elif 'vectors' in result:
                return result['vectors']
            else:
                print(f"Unexpected response structure: {result.keys()}")
                return result
        
        return result
    except Exception as e:
        print(f"Error invoking endpoint: {e}")
        raise

def main():
    endpoint_name = sys.argv[1] if len(sys.argv) > 1 else ENDPOINT_NAME
    
    print("-" * 80)
    print("TESTING JINA EMBEDDINGS V2 BASE ES")
    print("-" * 80)
    print(f"Endpoint: {endpoint_name}")
    
    try:
        # Check status
        sm = boto3.client('sagemaker')
        try:
            status = sm.describe_endpoint(EndpointName=endpoint_name)['EndpointStatus']
            print(f"Status: {status}")
            
            if status != 'InService':
                print("Endpoint is not ready.")
                return
        except Exception as e:
            print(f"Could not find endpoint {endpoint_name}: {e}")
            return

        # Test Data (Bilingual)
        sentences = [
            "The weather is lovely today.",
            "It's so sunny outside!",
            "He drove to the stadium.",
            "El clima está encantador hoy.",
            "¡Hace tanto sol afuera!",
            "Condujo hasta el estadio."
        ]
        
        print("\nTest Sentences:")
        for i, s in enumerate(sentences):
            print(f"   {i}. {s}")
            
        # Invoke
        embeddings = invoke_endpoint(sentences, endpoint_name)
        
        # Flatten structure if necessary
        clean_embeddings = []
        if isinstance(embeddings, list):
            for item in embeddings:
                vec = item
                # Recursively unwrap lists until we find a float list or empty list
                while isinstance(vec, list) and len(vec) > 0 and isinstance(vec[0], list):
                    vec = vec[0]
                clean_embeddings.append(vec)
            embeddings = clean_embeddings

        if not embeddings:
            print("No embeddings returned.")
            return

        emb_array = np.array(embeddings)
        print(f"\nReceived embeddings shape: {emb_array.shape}")
        
        # Similarity Analysis
        print("\nSimilarity Analysis (Cosine):")
        
        def cos_sim(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            
        # Compare English vs Spanish (Direct translations)
        pairs = [(0, 3), (1, 4), (2, 5)]
        print("\n   --- Translations (Expect High Similarity) ---")
        for i, j in pairs:
            if i < len(emb_array) and j < len(emb_array):
                sim = cos_sim(emb_array[i], emb_array[j])
                print(f"   '{sentences[i][:20]}...' <-> '{sentences[j][:20]}...': {sim:.4f}")
            
        # Compare Semantic Similarity
        print("\n   --- Semantic (Weather) ---")
        if len(emb_array) > 1:
            sim_weather = cos_sim(emb_array[0], emb_array[1])
            print(f"   '{sentences[0][:20]}...' <-> '{sentences[1][:20]}...': {sim_weather:.4f}")
        
        # Compare Unrelated
        print("\n   --- Unrelated ---")
        if len(emb_array) > 2:
            sim_diff = cos_sim(emb_array[0], emb_array[2])
            print(f"   '{sentences[0][:20]}...' <-> '{sentences[2][:20]}...': {sim_diff:.4f}")

    except Exception as e:
        print(f"\nError: {e}")

if __name__ == "__main__":
    main()