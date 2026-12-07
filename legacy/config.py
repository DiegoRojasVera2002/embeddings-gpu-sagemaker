# Configuración para el deployment de Jina Embeddings v4 en SageMaker
# Puedes modificar estos valores según tus necesidades

# Nombre del endpoint en SageMaker
ENDPOINT_NAME = "jina-embeddings-v4-endpoint"

# Tipo de instancia (GPU recomendada)
# Opciones:
#   - ml.g5.xlarge: ~$1.01/hora (recomendado para producción)
#   - ml.g5.2xlarge: ~$1.52/hora (mayor concurrencia)
#   - ml.p3.2xlarge: ~$3.82/hora (baja latencia)
INSTANCE_TYPE = "ml.g5.xlarge"

# Número de instancias
INSTANCE_COUNT = 1

# Nombre del rol IAM (si no estás en SageMaker Studio)
IAM_ROLE_NAME = "sagemaker_execution_role"

# Configuración del modelo
MODEL_ID = "jinaai/jina-embeddings-v4"
TRANSFORMERS_VERSION = "4.52.0"
PYTORCH_VERSION = "2.6.0"
PYTHON_VERSION = "py312"

# Configuración de request/response size (en bytes)
MAX_REQUEST_SIZE = "2000000000"  # 2GB
MAX_RESPONSE_SIZE = "2000000000"  # 2GB
