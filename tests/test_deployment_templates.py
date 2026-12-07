from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_aws_templates_are_valid_yaml_documents():
    yaml = pytest.importorskip("yaml")
    for relative in ("aws/template.yaml", "sagemaker/template.yaml"):
        path = ROOT / relative
        with path.open(encoding="utf-8") as source:
            document = yaml.compose(source)
        assert document is not None, relative


def test_sam_endpoint_permission_is_limited_to_the_configured_endpoint():
    template = (ROOT / "aws" / "template.yaml").read_text(encoding="utf-8")
    assert "sagemaker:InvokeEndpoint" in template
    assert "endpoint/${SageMakerEndpointName}" in template
    assert "SAGEMAKER_ENDPOINT_NAME: !Ref SageMakerEndpointName" in template


def test_sagemaker_endpoint_template_uses_network_isolation_and_pinned_image_input():
    template = (ROOT / "sagemaker" / "template.yaml").read_text(encoding="utf-8")
    assert "EnableNetworkIsolation: true" in template
    assert "Image: !Ref ImageUri" in template
    assert "ModelDataUrl: !Ref ModelDataUrl" in template
