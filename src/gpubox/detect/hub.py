"""Hugging Face Hub metadata for detection and planning. Rate limits, 5xx and transport errors are retried."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx2
from huggingface_hub import HfApi
from huggingface_hub.errors import (
    DisabledRepoError,
    GatedRepoError,
    HfHubHTTPError,
    HFValidationError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from gpubox.errors import GpuboxError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from huggingface_hub import ModelCardData
    from huggingface_hub.hf_api import RepoSibling

# Every error the Hub client raises for a read it couldn't make (final review F4: one rule for hub.fetch and
# configs._download). Its transport is httpx2: its ConnectError and timeouts are httpx2.TransportErrors, which are
# neither OSErrors nor httpx's own errors. HF_HUB_OFFLINE's OfflineModeIsEnabled is an OSError.
HUB_ERRORS = (HfHubHTTPError, httpx2.TransportError, OSError)
NETWORK_FIX = "check your network, or retry in a minute"
AUTH_FIX = "check HF_TOKEN (the Hub refuses an invalid token); unset it for a public model"
# M2b: what a person who can't read a repo does. The Hub grants access to one user, in a browser only, and gpubox never
# asks for, passes or stores a token: the person logs in, and huggingface_hub reads that login on every call.
# The fine-grained token permission a gated repo needs: without it the Hub answers a plain 403, not GatedRepo
GATED_SCOPE = "'Read access to contents of all public gated repos you can access'"
LOGIN = (
    "log in on this machine as that user with `hf auth login` (without installing it: `uvx --from huggingface_hub "
    f"hf auth login`); a read token is enough, and a fine-grained one needs {GATED_SCOPE} or this repo under its "
    "repository permissions"
)
TOKEN_FIX = (
    f"your Hugging Face login's token can't read this repo: a fine-grained token needs {GATED_SCOPE} (or this repo "
    "under its repository permissions), or log in with a read token; then plan again"
)
PRIVATE_FIX = (
    "for a private repo, log in on this machine as a user who can read it with `hf auth login` (without installing "
    "it: `uvx --from huggingface_hub hf auth login`)"
)


def access_fix(repo: str, approval: str) -> str:
    """gated-repo's fix: request access in the browser, where the owner's `approval` ("auto" or "manual") says how long
    it takes, then log in."""
    wait = (
        "access comes as soon as you accept its terms"
        if approval == "auto"
        else "its owner approves each request by hand, which can take days"
    )
    return f"request access on https://huggingface.co/{repo} in your browser ({wait}), then {LOGIN}"


LICENCE_MAX = 200  # events.LICENCE_MAX's value: hub never imports events (test_detect_hub pins they agree)


def licence_of(card: ModelCardData | None) -> str:
    """The licence a model card names (W6): its `license`, or its `license_name` when that is "other" (a licence of the
    repo's own), a list joined, cut to LICENCE_MAX (plan --json carries it whole); "" when it names none. Read from the
    card's own fields, never to_dict(): that rebuilds the model-index, which an odd one makes raise on a public repo
    too. The Hub's text: the card escapes it."""
    c = vars(card) if card else {}
    named = c.get("license") == "other" and c.get("license_name")
    lic = c.get("license_name") if named else c.get("license")
    return (", ".join(str(x) for x in lic) if isinstance(lic, list) else str(lic or ""))[:LICENCE_MAX]


def access_of(m: HubMeta) -> dict | None:
    """What a plan records of a gated or private repo (M2b: hashed, and the card shows it); None for a public, ungated
    one, whose plan stays as it was (W5)."""
    return {"gated": m.approval or None, "private": m.private, "licence": m.licence} if m.gated or m.private else None


def hub_status(e: BaseException) -> int | None:
    """The Hub's HTTP status: the error's own response, else its cause's (hf_hub_download wraps the HEAD's
    HfHubHTTPError in a LocalEntryNotFoundError, which has none)."""
    response = getattr(e, "response", None)
    if response is None:
        response = getattr(e.__cause__, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def retryable(e: BaseException) -> bool:
    """A transport error, a rate limit or a server error: asking again may help. Any other 4xx won't change."""
    status = hub_status(e)
    return status is None or status == 429 or status >= 500


def hub_failure(e: BaseException, cause: str, client_fix: str) -> GpuboxError:
    """hub-unavailable, with the fix for its kind: the network after retries, the token for a 401, else the HTTP
    status, which a retry won't change, and `client_fix`. A 403 is gated-repo, with the token's fix."""
    status = hub_status(e)
    if retryable(e):
        fix = NETWORK_FIX
    elif status == 401:
        fix = AUTH_FIX
    elif status == 403 and not isinstance(e, DisabledRepoError):
        # The Hub refuses this login's token for this repo with no GatedRepo code, so no GatedRepoError: a fine-grained
        # token without GATED_SCOPE, or one scoped to other repos. A public, ungated repo lets anyone read it, so a 403
        # there is the token's too, and the token is still what to change. A repo the Hub disabled stays
        # hub-unavailable: no login helps there.
        return GpuboxError("preflight", "gated-repo", cause, TOKEN_FIX)
    else:
        fix = f"the Hub answers HTTP {status}, which a retry won't change: {client_fix}"
    return GpuboxError("preflight", "hub-unavailable", cause, fix)


@dataclass(frozen=True)
class HubMeta:
    repo: str
    sha: str
    library_name: str | None
    pipeline_tag: str | None
    architectures: tuple[str, ...]
    tags: tuple[str, ...]
    gated: bool
    files: tuple[tuple[str, int], ...] = ()  # (path, bytes) at this sha; Part B stages from it
    # (safetensors dtype, parameters): the Hub's count of the weights' parameters per dtype, from the same model_info
    # response (vLLM reads the weights' dtype when config.json names none; sizing.weights_dtype)
    dtypes: tuple[tuple[str, int], ...] = ()
    # (path, "sha256:<hex>" | "git-blob:<hex>") at this sha: what the apply checks each staged file against (G10)
    oids: tuple[tuple[str, str], ...] = ()
    # M2b: how a gated repo's owner grants access ("auto" or "manual"; "" when it isn't gated), whether it is private
    # (read with a login that can), and the licence its model card names (licence_of)
    approval: str = ""
    private: bool = False
    licence: str = ""
    # where the files are when they aren't on the Hub (ship.sources): a folder's absolute path or an s3:// prefix;
    # "" for a Hub repo. Its plan's weights request carries it as Source, and staging reads the files from there
    source: str = ""
    # an S3 prefix's bucket region when it isn't the deployment's (the copy crosses regions), and the KMS keys its
    # staged objects are encrypted with (the apply's session may decrypt with those only)
    source_region: str = ""
    source_keys: tuple[str, ...] = ()


def oids_of(siblings: Iterable[RepoSibling]) -> tuple[tuple[str, str], ...]:
    """Each file's Hub oid at the pinned sha (P6 design 5.4 step 11): an LFS file's sha256, else its git blob id
    (only LFS files carry a sha256 on the Hub). A file listed without either (no files_metadata) has none."""
    out = []
    for s in siblings:
        if s.lfs is not None and s.lfs.sha256:
            out.append((s.rfilename, f"sha256:{s.lfs.sha256}"))
        elif s.blob_id:
            out.append((s.rfilename, f"git-blob:{s.blob_id}"))
    return tuple(out)


def fetch(repo: str, revision: str = "main", *, tries: int = 3) -> HubMeta:
    """Read with the login huggingface_hub finds: HF_TOKEN, then `hf auth login`'s file; gpubox passes no token. A
    gated repo is checked against that login on every read (W1): its listing is public, its files aren't."""
    api = HfApi()
    approval = ""
    for attempt in range(tries):
        try:
            info = api.model_info(repo, revision=revision, files_metadata=True)
            approval = info.gated if isinstance(info.gated, str) else ""
            if info.gated:  # the reader's own access, on every read (M2b)
                api.auth_check(repo)
            break
        except GatedRepoError as e:
            raise GpuboxError(
                "preflight",
                "gated-repo",
                f"{repo} is gated, and your Hugging Face login on this machine can't read it",
                access_fix(repo, approval),
            ) from e
        except HFValidationError as e:  # the client checks the repo ID before any request (a ValueError)
            raise GpuboxError(
                "preflight",
                "bad-model-id",
                f"{repo} is not a model ID the Hugging Face Hub accepts: {e}",
                "use the model's org/name ID from the Hub: letters, digits, '-', '_' and '.', up to 96 characters a "
                "part, starting and ending with a letter, digit or '_', with no '--', '..' or trailing '.git'",
            ) from e
        except RepositoryNotFoundError as e:
            raise GpuboxError(
                "preflight",
                "model-not-found",
                f"{repo} isn't on the Hugging Face Hub, or it is private and your Hugging Face login on this machine "
                "can't read it",
                f"check the model ID; {PRIVATE_FIX}",
            ) from e
        except RevisionNotFoundError as e:
            raise GpuboxError(
                "preflight",
                "revision-not-found",
                f"{repo} has no revision {revision!r}",
                "use a branch, tag or commit sha that exists",
            ) from e
        except HUB_ERRORS as e:
            if retryable(e) and attempt + 1 < tries:
                time.sleep(2**attempt)
                continue
            cause = f"the Hugging Face Hub failed for {repo} ({hub_status(e) or e})"
            raise hub_failure(e, cause, "check the model ID and revision") from e
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    counts = getattr(getattr(info, "safetensors", None), "parameters", None)
    dtypes = sorted((str(d), n) for d, n in counts.items() if isinstance(n, int)) if isinstance(counts, dict) else []
    return HubMeta(
        repo=repo,
        sha=info.sha,  # pyrefly: ignore[bad-argument-type]  the Hub always returns the sha for a model_info call
        library_name=info.library_name,
        pipeline_tag=info.pipeline_tag,
        architectures=tuple((info.config or {}).get("architectures") or ()),
        tags=tuple(info.tags or ()),
        gated=bool(info.gated),
        files=tuple(files),
        dtypes=tuple(dtypes),
        oids=oids_of(info.siblings or []),
        approval=approval,
        private=bool(info.private),
        licence=licence_of(info.card_data),
    )
