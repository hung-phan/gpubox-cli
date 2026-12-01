"""Hub reads that fail before any request: the Hub client validates the repo ID itself (validate_repo_id), and its
HFValidationError, a ValueError, is a classified preflight error, not an internal one. No request is sent, and the unit
network guard would fail the test if one were. The Hub client's own errors and model cards, built as values, for the
rest."""

from dataclasses import replace

import httpx2
import pytest
from huggingface_hub import ModelCardData
from huggingface_hub.errors import DisabledRepoError, HFValidationError

from gpubox.detect.hub import (
    GATED_SCOPE,
    LOGIN,
    NETWORK_FIX,
    PRIVATE_FIX,
    TOKEN_FIX,
    HubMeta,
    access_fix,
    access_of,
    fetch,
    hub_failure,
    licence_of,
    retryable,
)
from gpubox.errors import GpuboxError
from tests.harness.helpers import hub_error


@pytest.mark.parametrize("repo", ["org/name.", "org/name-", "org/" + "a" * 97, "org/name.git", "org/a--b"])
def test_an_id_the_hub_client_refuses_is_bad_model_id(repo):
    with pytest.raises(GpuboxError) as e:
        fetch(repo)
    assert (e.value.cls, e.value.code, e.value.exit_code) == ("preflight", "bad-model-id", 10)
    assert e.value.cause.startswith(f"{repo} is not a model ID the Hugging Face Hub accepts: ")
    assert e.value.fix == (
        "use the model's org/name ID from the Hub: letters, digits, '-', '_' and '.', up to 96 characters a part, "
        "starting and ending with a letter, digit or '_', with no '--', '..' or trailing '.git'"
    )
    assert isinstance(e.value.__cause__, HFValidationError)


@pytest.mark.parametrize(
    "card,want",
    [
        ({}, ""),
        ({"license": "mit"}, "mit"),
        ({"license": "other", "license_name": "some-non-commercial-license"}, "some-non-commercial-license"),
        ({"license": "other"}, "other"),
        ({"license": ["mit", "apache-2.0"]}, "mit, apache-2.0"),
        ({"license": "x" * 5000}, "x" * 200),  # cut to events.LICENCE_MAX: plan --json carries it whole
    ],
)
def test_the_licence_is_the_model_cards_own_name(card, want):
    """W6: the card's `license`, or its `license_name` when that is "other" (a licence of the repo's own), a list
    joined; "" when it names none, which the card shows as "not stated"."""
    assert licence_of(ModelCardData(**card)) == want
    assert licence_of(None) == ""  # a repo with no card


def test_the_licence_of_a_card_whose_model_index_breaks_to_dict():
    """A public repo's card with a list-valued split in its model-index: model_info loads it (ignore_metadata_errors),
    but to_dict() raises. The licence is read from the card's fields, so the plan goes on."""
    index = [
        {
            "name": "m",
            "results": [
                {
                    "task": {"type": "t"},
                    "dataset": {"type": "d", "name": "D", "split": ["a", "b"]},
                    "metrics": [{"type": "acc", "value": 1}],
                }
            ],
        }
    ]
    card = ModelCardData(license="mit", ignore_metadata_errors=True, **{"model-index": index})
    with pytest.raises(TypeError):
        card.to_dict()
    assert licence_of(card) == "mit"


def test_the_access_fix_sends_the_person_to_their_browser_then_to_their_own_login():
    """Q5 and W10: access is granted in a browser only, to one user, and the person logs in themselves. The wait is
    the owner's: automatic approval, or by hand (also when the Hub didn't say)."""
    assert access_fix("o/n", "auto") == (
        "request access on https://huggingface.co/o/n in your browser (access comes as soon as you accept its terms), "
        f"then {LOGIN}"
    )
    for approval in ("manual", ""):
        assert "(its owner approves each request by hand, which can take days)" in access_fix("o/n", approval)
    for fix in (LOGIN, PRIVATE_FIX):
        assert "`hf auth login`" in fix and "`uvx --from huggingface_hub hf auth login`" in fix
        assert "HF_TOKEN" not in fix  # one login every gpubox process reads: gpubox approve and gpubox ui too
    assert GATED_SCOPE in LOGIN and GATED_SCOPE in TOKEN_FIX  # the fine-grained token's permission, by its name


def test_a_plain_403_is_gated_repo_with_the_tokens_fix_bare_or_wrapped():
    """A fine-grained token without GATED_SCOPE gets a 403 with no GatedRepo code: a plain HfHubHTTPError from
    model_info or auth_check, or, from hf_hub_download's HEAD, a LocalEntryNotFoundError raised from it (which has no
    response of its own). Neither is retried, and both are gated-repo with the token's fix, not hub-unavailable."""
    for e in (hub_error(403), hub_error(403, wrapped=True)):
        assert not retryable(e)
        err = hub_failure(e, "the Hugging Face Hub failed for o/n (403)", "check the model ID and revision")
        assert (err.cls, err.code, err.exit_code, err.fix) == ("preflight", "gated-repo", 10, TOKEN_FIX)


def test_the_hubs_own_trouble_is_still_retried_and_a_disabled_repo_is_not_a_login():
    for e in (hub_error(503), hub_error(429), hub_error(503, wrapped=True), hub_error(429, wrapped=True)):
        assert retryable(e) and hub_failure(e, "c", "f").fix == NETWORK_FIX
    resp = httpx2.Response(403, request=httpx2.Request("GET", "https://huggingface.co/api/models/o/n"))
    err = hub_failure(DisabledRepoError("403", response=resp), "c", "check the model ID and revision")
    want = "the Hub answers HTTP 403, which a retry won't change: check the model ID and revision"
    assert (err.code, err.fix) == ("hub-unavailable", want)


def test_only_a_gated_or_private_repo_has_hub_access():
    """W5: a public, ungated repo's plan carries nothing new."""
    m = HubMeta(repo="o/n", sha="0" * 40, library_name=None, pipeline_tag=None, architectures=(), tags=(), gated=False)
    assert access_of(m) is None
    gated = replace(m, gated=True, approval="manual", licence="some-licence")
    assert access_of(gated) == {"gated": "manual", "private": False, "licence": "some-licence"}
    assert access_of(replace(m, private=True)) == {"gated": None, "private": True, "licence": ""}


def test_the_licence_cut_is_the_plan_schemas_limit():
    from gpubox import events
    from gpubox.detect import hub

    assert hub.LICENCE_MAX == events.LICENCE_MAX
