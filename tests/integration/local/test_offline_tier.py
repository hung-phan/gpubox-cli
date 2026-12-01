"""The offline guard (tests/conftest.py, `offline_tier`) covers tests/integration/local too. These tests start real
gpubox processes, and a child started here inherits the cleared environment, so it finds no AWS credentials either
(tests/unit/test_offline_tier.py checks the same in-process)."""

import os
import subprocess
import sys

from tests.harness.helpers import NO_AWS

CHILD = "import boto3; print(boto3.Session(region_name='us-east-1').get_credentials())"


def test_a_child_process_of_a_local_test_finds_no_aws_credentials():
    for k in NO_AWS:
        assert k not in os.environ, k
    assert os.environ["AWS_EC2_METADATA_DISABLED"] == "true"
    out = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, check=True, timeout=60)
    assert out.stdout.strip() == "None", out.stderr
