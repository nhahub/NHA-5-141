FROM public.ecr.aws/lambda/python:3.11

COPY aws/requirements-lambda.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN python -m pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

COPY adaptive_engine.py adaptive_policy.py decision_layer.py common.py learner_store.py question_bank.py review_store.py aws_integration.py sagemaker_client.py ${LAMBDA_TASK_ROOT}/
COPY aws_lambda/ ${LAMBDA_TASK_ROOT}/aws_lambda/
COPY results/calibrated_model.joblib results/threshold.json ${LAMBDA_TASK_ROOT}/results/
COPY aws/packaged_question_bank.csv ${LAMBDA_TASK_ROOT}/data/question_bank.csv

CMD ["aws_lambda.app.lambda_handler"]
