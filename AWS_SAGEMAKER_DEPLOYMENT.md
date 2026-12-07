# AWS and SageMaker deployment preparation

This package is prepared for a later deployment. **No AWS account, credentials, stack, endpoint, bucket, or ECR image
was accessed or created while preparing it.** Creating the endpoint and API stacks below creates billable resources;
run those commands only when you are ready and have selected an AWS account and Region.

## Windows prerequisites

- Install Python 3.11 and enable `python.exe` on PATH. Open a new PowerShell window and check `python --version`;
  these commands use `python` directly and do not require the optional `py` launcher.
- Install Docker Desktop and start its Linux container engine. The Docker CLI alone is not enough to build or run
  the images.
- Install AWS CLI v2 and the AWS SAM CLI using the official [AWS CLI Windows installer](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
  and [SAM CLI Windows installer](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/install-sam-cli.html).
- Configure a profile for an AWS account with permission to create the listed CloudFormation, IAM, ECR, S3,
  SageMaker, Lambda, API Gateway, and DynamoDB resources. Use an existing same-Region S3 bucket and a SageMaker
  execution role that can pull the ECR image and read the model object.

Open PowerShell in this folder and verify the local tools before deployment:

```powershell
python --version
docker version
aws --version
sam --version
aws sts get-caller-identity
```

## Merged architecture and model boundary

- The default Student/Teacher demo and `/predict` policy keep the existing calibrated LinearSVC, its three decisions,
  and its reviewed-model files unchanged.
- The additional `research_v0_3/` dataset and candidate artifacts are separate. Its 6,600 examples are synthetic and
  pending human review; they are not loaded into the default model, dashboard evaluation, or training path.
- SageMaker hosts the unchanged current probability model. The Lambda API keeps the current vocabulary guard,
  confidence policy, hints, DynamoDB review queue, and learner-history logic. Set the optional
  `SageMakerEndpointName` SAM parameter to route probabilities through the SageMaker endpoint; leave it blank to
  run the same packaged model inside Lambda.
- SageMaker inference runs in a custom Python 3.11 container pinned to scikit-learn 1.8.0, matching the serialized
  current model. The Lambda image has its own pinned requirements. Never load a joblib artifact from an untrusted
  source.

SageMaker custom containers must listen on port 8080 and implement `GET /ping` and `POST /invocations`; this
container implements that contract. See [SageMaker custom inference containers](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html).
The model archive is a `tar.gz` with model and threshold artifacts, which SageMaker extracts under `/opt/ml/model`;
see [SageMaker model artifacts](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html).

## 1. Build and test locally

From the project root, install the main dependencies and run the tests before preparing deployment artifacts:

```powershell
python --version    # Use Python 3.11.x for parity with the deployment containers
python -m pip install -r requirements.txt
python -m pytest -q
```

Package the current model unchanged and check its reported SHA256 against the project file:

```powershell
python sagemaker\package_model.py
Get-FileHash results\calibrated_model.joblib -Algorithm SHA256
```

The SageMaker image requires Docker. Build the image locally:

```powershell
docker build --platform linux/amd64 -f sagemaker\serve\Dockerfile -t adaptive-tutor-sagemaker:current .
```

The image can be smoke-tested locally by mounting `sagemaker/build/model.tar.gz` contents at `/opt/ml/model`, then
checking `GET /ping` and posting `{"answers":["a course-related answer"]}` to `/invocations`. The Lambda and
Streamlit tests use local fakes/AppTest; a real SageMaker endpoint invocation has not been performed.

## 2. Create the SageMaker endpoint (later, billable)

Choose an existing S3 bucket and ECR repository in the same Region as the SageMaker endpoint, then set values in your
PowerShell session. Use an existing execution role that trusts `sagemaker.amazonaws.com`, can pull the selected ECR
image, and can read only this model archive from S3.

```powershell
$Region = "us-east-1"
$AccountId = aws sts get-caller-identity --query Account --output text
$Bucket = "YOUR_EXISTING_BUCKET"
$Repo = "adaptive-tutor-sagemaker"
$ImageTag = "current"
$Endpoint = "adaptive-tutor-current"
$SageMakerRoleArn = "arn:aws:iam::${AccountId}:role/YOUR_SAGEMAKER_EXECUTION_ROLE"

aws ecr create-repository --repository-name $Repo --region $Region
$Registry = "${AccountId}.dkr.ecr.${Region}.amazonaws.com"
aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin $Registry
docker tag "adaptive-tutor-sagemaker:current" "${Registry}/${Repo}:${ImageTag}"
docker push "${Registry}/${Repo}:${ImageTag}"

aws s3 cp sagemaker\build\model.tar.gz "s3://${Bucket}/adaptive-tutor/models/current/model.tar.gz" --region $Region

aws cloudformation deploy `
  --template-file sagemaker\template.yaml `
  --stack-name adaptive-tutor-sagemaker `
  --region $Region `
  --parameter-overrides `
    EndpointName=$Endpoint `
    ImageUri="${Registry}/${Repo}:${ImageTag}" `
    ModelDataUrl="s3://${Bucket}/adaptive-tutor/models/current/model.tar.gz" `
    SageMakerExecutionRoleArn=$SageMakerRoleArn
```

An always-on real-time endpoint continues to incur charges while it exists. Remove it when you stop using it:

```powershell
aws cloudformation delete-stack --stack-name adaptive-tutor-sagemaker --region $Region
```

The model S3 object is not automatically removed by this stack. Preserve or delete it according to your retention
requirements.

## 3. Optionally connect the Lambda API to SageMaker

After the endpoint is `InService`, build and deploy the SAM API. Its Lambda role receives `sagemaker:InvokeEndpoint`
permission scoped to the endpoint name only when `SageMakerEndpointName` is non-empty. Leave the parameter blank to
use Lambda's local copy of the same model.

```powershell
sam validate --lint --template-file aws\template.yaml
sam build --use-container --template-file aws\template.yaml
sam deploy --guided --template-file aws\template.yaml --parameter-overrides SageMakerEndpointName=$Endpoint
```

The API Gateway routes use AWS_IAM authorization. Scope student and teacher caller roles to the corresponding output
ARNs; never place AWS keys in the browser or Streamlit code. The current identity model still uses a caller-supplied
demo student ID, so add an identity provider and bind learner IDs to authenticated claims before classroom use.

## Current limitations

- No AWS or SageMaker resources were deployed, and no real AWS endpoint has been invoked.
- The SageMaker model is the original 10-class calibrated classifier. New v0.3 candidate models use a distinct
  five-class correctness plus diagnosis pipeline, are from synthetic data, and remain research-only.
- SageMaker serving returns probabilities; the existing Lambda/Streamlit code retains decision policy and storage.
- A production student identity provider, privacy review, teacher review of the new dataset, cost review, VPC setup,
  alarms, and endpoint load testing remain required before real classroom use.
- `sam validate` and Docker builds must be run in an environment with AWS SAM CLI and Docker available. They were not
  run as part of this preparation.
