import pytest

from tests.spike import sm


@pytest.mark.aws
def test_session_pins_test_account():
    s = sm.session()
    assert s.client("sts").get_caller_identity()["Account"] == sm.ACCOUNT
    assert s.region_name == sm.REGION


@pytest.mark.aws
def test_session_credentials_are_refreshable():
    creds = sm.session()._session.get_credentials()
    assert type(creds).__name__ == "RefreshableCredentials"


def test_run_names_fit_sagemaker_limits():
    run = sm.Run(run_id="m0a-3fa9c2", session=None)
    assert run.app == "test-m0a-3fa9c2"
    assert run.name("endpoint-config-x") == "gpubox-m0a-3fa9c2-endpoint-config-x"
    assert {"Key": "gpubox:app", "Value": "test-m0a-3fa9c2"} in run.tags()
    assert run.prefix == "spike/m0a-3fa9c2/"
    with pytest.raises(ValueError):
        run.name("x" * 60)
