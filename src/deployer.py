"""
Deployer - Maneja el despliegue de modelos en SageMaker.
"""
import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel, get_huggingface_llm_image_uri
from sagemaker.async_inference import AsyncInferenceConfig
from sagemaker.serializers import JSONSerializer
from sagemaker.deserializers import JSONDeserializer
from src.registry import ModelConfig, Framework

class Deployer:
    """Despliega modelos de embeddings en SageMaker."""

    def __init__(self, region: str = "us-east-2", role_name: str = "sagemaker_execution_role"):
        self.region = region
        self.role_name = role_name
        self._role = None
        self._session = None

    @property
    def role(self) -> str:
        if self._role is None:
            self._role = self._get_role()
        return self._role

    @property
    def session(self) -> sagemaker.Session:
        if self._session is None:
            boto_session = boto3.Session(region_name=self.region)
            self._session = sagemaker.Session(boto_session=boto_session)
        return self._session

    def _get_role(self) -> str:
        try:
            return sagemaker.get_execution_role()
        except ValueError:
            iam = boto3.client('iam', region_name=self.region)
            return iam.get_role(RoleName=self.role_name)['Role']['Arn']

    def deploy(self, config: ModelConfig, wait: bool = True) -> str:
        """Despliega un modelo y retorna el nombre del endpoint."""
        print(f"[Deploy] {config.name}")
        print(f"  Model: {config.hf_model_id}")
        print(f"  Framework: {config.framework.value}")
        print(f"  Instance: {config.instance_type}")

        if config.framework == Framework.TEI:
            return self._deploy_tei(config)
        elif config.framework == Framework.TEI_CUSTOM:
            return self._deploy_tei_custom(config)
        elif config.framework == Framework.PYTORCH:
            return self._deploy_pytorch(config)
        else:
            raise ValueError(f"Framework no soportado: {config.framework}")

    def _deploy_tei(self, config: ModelConfig) -> str:
        """Despliega usando TEI (Text Embeddings Inference)."""
        image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=config.tei_version)
        print(f"  Image: {image_uri}")

        model = HuggingFaceModel(
            role=self.role,
            image_uri=image_uri,
            env={"HF_MODEL_ID": config.hf_model_id},
            sagemaker_session=self.session,
        )

        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=config.instance_type,
            endpoint_name=config.endpoint_name,
        )
        print(f"  Endpoint: {config.endpoint_name}")
        return config.endpoint_name

    def _deploy_tei_custom(self, config: ModelConfig) -> str:
        """Despliega usando una imagen TEI custom desde ECR."""
        image_uri = config.custom_image_uri
        print(f"  Image (custom): {image_uri}")

        model = HuggingFaceModel(
            role=self.role,
            image_uri=image_uri,
            env={
                "HF_MODEL_ID": config.hf_model_id,
                "PORT": "8080",
            },
            sagemaker_session=self.session,
        )

        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=config.instance_type,
            endpoint_name=config.endpoint_name,
        )
        print(f"  Endpoint: {config.endpoint_name}")
        return config.endpoint_name

    def _deploy_pytorch(self, config: ModelConfig) -> str:
        """Despliega usando PyTorch con código custom."""
        model = HuggingFaceModel(
            role=self.role,
            transformers_version='4.37.0',
            pytorch_version='2.1.0',
            py_version='py310',
            source_dir=config.code_dir,
            entry_point=config.entry_point,
            env=config.env_vars,
            sagemaker_session=self.session,
        )

        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=config.instance_type,
            endpoint_name=config.endpoint_name,
            serializer=JSONSerializer(),
            deserializer=JSONDeserializer(),
        )
        print(f"  Endpoint: {config.endpoint_name}")
        return config.endpoint_name

    def deploy_async(self, config: ModelConfig, s3_output: str = None, min_instances: int = 0, max_instances: int = 3) -> str:
        """Despliega un modelo en modo async con auto-scaling (scale-to-zero)."""
        print(f"[Deploy Async] {config.name}")
        print(f"  Model: {config.hf_model_id}")
        print(f"  Framework: {config.framework.value}")
        print(f"  Instance: {config.instance_type}")
        print(f"  Auto-scaling: {min_instances}-{max_instances} instancias")

        endpoint_name = f"{config.endpoint_name}-async"

        # Determinar S3 output path
        if s3_output is None:
            account = boto3.client('sts', region_name=self.region).get_caller_identity()['Account']
            s3_output = f"s3://sagemaker-{self.region}-{account}/async-inference/output/"

        print(f"  S3 Output: {s3_output}")

        async_config = AsyncInferenceConfig(
            output_path=s3_output,
            max_concurrent_invocations_per_instance=10,
        )

        # Crear modelo según framework
        model = self._create_model(config)

        predictor = model.deploy(
            initial_instance_count=1,
            instance_type=config.instance_type,
            endpoint_name=endpoint_name,
            async_inference_config=async_config,
        )

        # Configurar auto-scaling
        self._setup_autoscaling(endpoint_name, min_instances, max_instances)

        print(f"  Endpoint: {endpoint_name}")
        return endpoint_name

    def _create_model(self, config: ModelConfig) -> HuggingFaceModel:
        """Crea el HuggingFaceModel según el framework."""
        if config.framework == Framework.TEI:
            image_uri = get_huggingface_llm_image_uri("huggingface-tei", version=config.tei_version)
            return HuggingFaceModel(
                role=self.role,
                image_uri=image_uri,
                env={"HF_MODEL_ID": config.hf_model_id},
                sagemaker_session=self.session,
            )
        elif config.framework == Framework.TEI_CUSTOM:
            return HuggingFaceModel(
                role=self.role,
                image_uri=config.custom_image_uri,
                env={"HF_MODEL_ID": config.hf_model_id, "PORT": "8080"},
                sagemaker_session=self.session,
            )
        elif config.framework == Framework.PYTORCH:
            return HuggingFaceModel(
                role=self.role,
                transformers_version='4.37.0',
                pytorch_version='2.1.0',
                py_version='py310',
                source_dir=config.code_dir,
                entry_point=config.entry_point,
                env=config.env_vars,
                sagemaker_session=self.session,
            )
        else:
            raise ValueError(f"Framework no soportado: {config.framework}")

    def _setup_autoscaling(self, endpoint_name: str, min_capacity: int, max_capacity: int):
        """Configura auto-scaling para un endpoint async."""
        aas = boto3.client('application-autoscaling', region_name=self.region)
        resource_id = f"endpoint/{endpoint_name}/variant/AllTraffic"

        aas.register_scalable_target(
            ServiceNamespace='sagemaker',
            ResourceId=resource_id,
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            MinCapacity=min_capacity,
            MaxCapacity=max_capacity,
        )

        # Política 1: Escalar de 0 a 1 cuando hay requests en cola sin capacidad
        aas.put_scaling_policy(
            PolicyName=f"{endpoint_name}-scale-from-zero",
            ServiceNamespace='sagemaker',
            ResourceId=resource_id,
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            PolicyType='TargetTrackingScaling',
            TargetTrackingScalingPolicyConfiguration={
                'TargetValue': 1.0,
                'CustomizedMetricSpecification': {
                    'MetricName': 'HasBacklogWithoutCapacity',
                    'Namespace': 'AWS/SageMaker',
                    'Dimensions': [{'Name': 'EndpointName', 'Value': endpoint_name}],
                    'Statistic': 'Average',
                },
                'ScaleInCooldown': 300,
                'ScaleOutCooldown': 60,
            },
        )

        # Política 2: Escalar de 1 a N basado en backlog por instancia
        aas.put_scaling_policy(
            PolicyName=f"{endpoint_name}-scaling-policy",
            ServiceNamespace='sagemaker',
            ResourceId=resource_id,
            ScalableDimension='sagemaker:variant:DesiredInstanceCount',
            PolicyType='TargetTrackingScaling',
            TargetTrackingScalingPolicyConfiguration={
                'TargetValue': 5.0,
                'CustomizedMetricSpecification': {
                    'MetricName': 'ApproximateBacklogSizePerInstance',
                    'Namespace': 'AWS/SageMaker',
                    'Dimensions': [{'Name': 'EndpointName', 'Value': endpoint_name}],
                    'Statistic': 'Average',
                },
                'ScaleInCooldown': 300,
                'ScaleOutCooldown': 60,
            },
        )
        print(f"  Auto-scaling: min={min_capacity}, max={max_capacity}")

    def delete(self, endpoint_name: str) -> bool:
        """Elimina un endpoint."""
        sm = boto3.client('sagemaker', region_name=self.region)
        try:
            sm.delete_endpoint(EndpointName=endpoint_name)
            print(f"[Delete] {endpoint_name}")
            return True
        except Exception as e:
            print(f"[Error] {endpoint_name}: {e}")
            return False

    def list_endpoints(self) -> list[dict]:
        """Lista endpoints activos."""
        sm = boto3.client('sagemaker', region_name=self.region)
        response = sm.list_endpoints()
        return [{"name": e["EndpointName"], "status": e["EndpointStatus"]} for e in response["Endpoints"]]

    def status(self, endpoint_name: str) -> str:
        """Obtiene el estado de un endpoint."""
        sm = boto3.client('sagemaker', region_name=self.region)
        try:
            return sm.describe_endpoint(EndpointName=endpoint_name)["EndpointStatus"]
        except:
            return "NotFound"
