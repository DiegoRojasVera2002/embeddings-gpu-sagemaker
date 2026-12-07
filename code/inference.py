import logging
import sys
import os
import json
import torch
from sentence_transformers import SentenceTransformer

# Logging configuration
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler(sys.stdout))

def model_fn(model_dir):
    """
    Loads the Jina Embeddings v2 model when the endpoint starts.
    """
    logger.info("Loading model...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    
    model_id = os.environ.get("HF_MODEL_ID", "jinaai/jina-embeddings-v2-base-es")
    logger.info(f"Model ID: {model_id}")
    
    try:
        model = SentenceTransformer(model_id, trust_remote_code=True, device=str(device))
        logger.info("Model loaded successfully.")
        return model
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise

def predict_fn(data, model):
    """
    Generates embeddings for the input text.
    """
    sentences = []
    
    # Input normalization
    if isinstance(data, dict):
        if "inputs" in data:
            sentences = data["inputs"]
        elif "texts" in data:
            sentences = data["texts"]
        else:
            sentences = list(data.values())[0] if data else []
    elif isinstance(data, list):
        sentences = data
    else:
        sentences = [str(data)]
        
    if not isinstance(sentences, list):
        sentences = [sentences]
        
    logger.info(f"Encoding {len(sentences)} sentences.")
    
    try:
        embeddings = model.encode(sentences)
        
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
            
        return {"embeddings": embeddings}
    except Exception as e:
        logger.error(f"Error during encoding: {e}")
        raise

def input_fn(request_body, content_type='application/json'):
    if content_type == 'application/json':
        return json.loads(request_body)
    else:
        raise ValueError(f"Unsupported content type: {content_type}")

def output_fn(prediction, accept='application/json'):
    if accept == 'application/json':
        return json.dumps(prediction), accept
    else:
        raise ValueError(f"Unsupported accept type: {accept}")
