import boto3
import json
import time
import numpy as np
import concurrent.futures

def benchmark_endpoint(endpoint_name, batch_size=32, num_batches=10, concurrency=1):
    """
    Benchmarks a SageMaker endpoint for throughput and latency.
    """
    print(f"\nBenchmarking Endpoint: {endpoint_name}")
    print(f"Configuration: Batch Size={batch_size}, Batches={num_batches}, Concurrency={concurrency}")
    
    runtime = boto3.client('sagemaker-runtime')
    
    # Generate dummy payload
    dummy_text = "This is a benchmark sentence to test the embedding model performance."
    payload = {'inputs': [dummy_text] * batch_size}
    payload_json = json.dumps(payload)
    
    latencies = []
    
    def send_request():
        start = time.time()
        try:
            response = runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType='application/json',
                Body=payload_json
            )
            # Read response to ensure completion
            _ = response['Body'].read()
            return time.time() - start
        except Exception as e:
            print(f"Request failed: {e}")
            return None

    print("Starting benchmark...")
    start_time = time.time()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(send_request) for _ in range(num_batches)]
        
        for future in concurrent.futures.as_completed(futures):
            latency = future.result()
            if latency:
                latencies.append(latency)
                
    total_time = time.time() - start_time
    
    if not latencies:
        print("Benchmark failed: No successful requests.")
        return

    # Calculate metrics
    avg_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    p99_latency = np.percentile(latencies, 99)
    total_docs = batch_size * num_batches
    throughput = total_docs / total_time
    
    print("-" * 60)
    print(f"Results for {endpoint_name}:")
    print(f"  Total Requests:    {num_batches}")
    print(f"  Total Documents:   {total_docs}")
    print(f"  Concurrency:       {concurrency}")
    print(f"  Throughput:        {throughput:.2f} docs/sec")
    print(f"  Avg Latency/Batch: {avg_latency*1000:.2f} ms")
    print(f"  P95 Latency/Batch: {p95_latency*1000:.2f} ms")
    print(f"  P99 Latency/Batch: {p99_latency*1000:.2f} ms")
    print("-" * 60)
    
    return {
        'endpoint': endpoint_name,
        'throughput': throughput,
        'avg_latency': avg_latency
    }

if __name__ == "__main__":
    # Define endpoints to test
    endpoints = [
        'jina-v2-es-pytorch',
        'jina-v2-es-tei'
    ]
    
    sm_client = boto3.client('sagemaker')
    active_endpoints = []
    
    # Check which endpoints are active
    print("Checking active endpoints...")
    try:
        response = sm_client.list_endpoints(StatusEquals='InService')
        active_names = [e['EndpointName'] for e in response['Endpoints']]
        
        for ep in endpoints:
            if ep in active_names:
                active_endpoints.append(ep)
            else:
                print(f"Endpoint {ep} is not active. Skipping.")
                
    except Exception as e:
        print(f"Error listing endpoints: {e}")
        exit(1)
        
    if not active_endpoints:
        print("No active endpoints found to benchmark.")
        exit(0)
        
    # Run benchmarks
    results = []
    for ep in active_endpoints:
        # Warmup
        print(f"Warming up {ep}...")
        benchmark_endpoint(ep, batch_size=1, num_batches=5, concurrency=1)
        
        # Real test
        res = benchmark_endpoint(ep, batch_size=32, num_batches=100, concurrency=4)
        if res:
            results.append(res)
            
    # Comparative summary
    if len(results) > 1:
        print("\n" + "=" * 60)
        print("COMPARATIVE SUMMARY")
        print("=" * 60)
        print(f"{'Endpoint':<25} | {'Throughput':<15} | {'Avg Latency':<15}")
        print("-" * 60)
        for res in results:
            print(f"{res['endpoint']:<25} | {res['throughput']:.2f} docs/s    | {res['avg_latency']*1000:.2f} ms")
        print("-" * 60)
