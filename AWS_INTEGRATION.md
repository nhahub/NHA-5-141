# AWS API preparation (no deployment performed)

This is an opt-in serverless backend prepared with AWS SAM. No stack has been deployed, and no AWS credentials were
read or used. The existing LinearSVC artifact and decision policy are copied into the Lambda container unchanged;
the Lambda image pins scikit-learn to the model's 1.8.0 version.

## Architecture

- API Gateway **REST API** with AWS IAM/SigV4 authorization on every route. Caller roles must be granted only the
  route ARNs they need. AWS SAM documents IAM authorization for REST APIs and supports `AWS_IAM` as the default
  authorizer: [SAM API authorization](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/serverless-property-api-apiauth.html).
- A Python 3.11 Lambda **container image** bundles the current model, threshold configuration, and exact policy
  implementation. SAM builds image functions from Docker metadata: [SAM image builds](https://docs.aws.amazon.com/serverless-application-model/latest/developerguide/serverless-sam-cli-using-build.html).
- An optional SageMaker real-time endpoint can host the same serialized LinearSVC probability model. Set the SAM
  parameter `SageMakerEndpointName` to route probability requests through it; the Lambda keeps the decision policy,
  out-of-domain guard, review storage, and adaptive rules. The detailed container and CloudFormation setup is in
  `AWS_SAGEMAKER_DEPLOYMENT.md`.
- Two DynamoDB on-demand tables store the review queue and learner attempts/mastery evidence. The function role has
  table-scoped read/write actions and no table creation or deletion permissions. The tables are retained when a stack
  is deleted or replaced.
- Bedrock is disabled; the existing static hints are used. Student text is not sent to a generative model.

## API routes

| Method | Path | Use | Caller access |
|---|---|---|---|
| `POST` | `/predict` | Run the existing classifier, persist the attempt, return the student-safe decision and next activity | Student service role |
| `GET` | `/reviews?status=pending` | Read up to 100 review records | Teacher role |
| `POST` | `/reviews/{review_id}` | Save a teacher label and feedback; link the result to learner history | Teacher role |

The `/predict` response omits the predicted class for `needs_review`. Review routes expose student answers and must be
limited to the teacher role using the route-specific IAM ARNs in the SAM outputs. Do not put AWS credentials in a
browser or the Streamlit source.

## Build and validate locally

Install Docker Desktop and AWS SAM CLI first. These commands do not create AWS resources:

    sam validate --lint --template-file aws/template.yaml
    sam build --use-container --template-file aws/template.yaml

`sam local start-api` needs a local DynamoDB service or configured AWS credentials, so the included unit tests use
Moto instead. The deployment command, for a later explicitly approved step, is:

    sam deploy --guided --template-file aws/template.yaml

That command creates billable AWS resources; it was **not run**. The DynamoDB tables use on-demand billing, and the
stack retains them after stack deletion to avoid accidental loss of student records. Deleting retained tables requires
a separate manual action.

## Local demo and limits

- Streamlit continues to use local SQLite by default. It is not wired to call this IAM-protected API, so local browser
  use does not require cloud credentials.
- The API has IAM caller authentication, but it does not map each student ID to a signed-in student identity. It is a
  backend integration scaffold, not ready for a multi-student classroom until an identity provider and student-level
  authorization are added.
- DynamoDB review resolution and learner-history linking are separate writes; an interruption between them can leave
  the review saved before the history row is updated.
- The API bundles the current 10-class model by default. An optional SageMaker endpoint can serve the same model;
  setup instructions and infrastructure files are prepared, but they have not been deployed or live-tested.
- The `uncertain` intake label and reviewed question bank are not part of this model image. The separately merged v0.3
  synthetic dataset is not fed into this model and no retraining is performed.
- Bedrock semantic hint validation and classroom identity setup remain future work.
