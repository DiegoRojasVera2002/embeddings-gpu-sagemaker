#!/usr/bin/env python3
"""
SageMaker wrapper for TEI.
This provides the /ping and /invocations endpoints that SageMaker expects.
"""

from flask import Flask, request, jsonify
import requests
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TEI_URL = "http://localhost:8081"

@app.route('/ping', methods=['GET'])
def ping():
    """Health check endpoint"""
    try:
        response = requests.get(f"{TEI_URL}/health", timeout=2)
        if response.status_code == 200:
            return '', 200
        else:
            return '', 500
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return '', 500

@app.route('/invocations', methods=['POST'])
def invocations():
    """Inference endpoint"""
    try:
        # Get input data
        data = request.get_json()
        
        # Extract inputs
        if isinstance(data, dict):
            if "inputs" in data:
                inputs = data["inputs"]
            elif "texts" in data:
                inputs = data["texts"]
            else:
                inputs = list(data.values())[0] if data else []
        else:
            inputs = data
        
        # Ensure inputs is a list
        if not isinstance(inputs, list):
            inputs = [inputs]
        
        logger.info(f"Processing {len(inputs)} inputs")
        
        # Call TEI
        tei_response = requests.post(
            f"{TEI_URL}/embed",
            json={"inputs": inputs},
            headers={"Content-Type": "application/json"},
            timeout=60
        )
        
        if tei_response.status_code != 200:
            logger.error(f"TEI error: {tei_response.text}")
            return jsonify({"error": "TEI inference failed"}), 500
        
        # Return embeddings
        result = tei_response.json()
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    logger.info("Starting SageMaker wrapper on port 8080...")
    # Run on port 8080 (SageMaker's default port)
    app.run(host='0.0.0.0', port=8080, threaded=True)
