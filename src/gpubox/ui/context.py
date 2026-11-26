"""What one `gpubox ui` app's routes share (UiContext): its launch (port, Host names, token and CSRF secret), the
invoke sessions, the caps, the EKS forwards, its renders of the pending plans and the pages read into memory."""

from __future__ import annotations

import ipaddress
import secrets
import threading
from dataclasses import dataclass, field
from functools import cached_property
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gpubox.config import UserConfig
from gpubox.ui.listen import LOOPBACK, Listen

if TYPE_CHECKING:
    from gpubox.invoke.sagemaker import Clients
    from gpubox.ui.consent_routes import Renders
    from gpubox.ui.job_runs import JobRuns
    from gpubox.ui.limits import Limits

TOKEN_COOKIE, CSRF_COOKIE = "gpubox_token", "gpubox_csrf"
# The app's built assets, by suffix: the OS's mimetypes table can say text/plain for .js (Windows), which nosniff blocks
ASSET_TYPES = {".js": "text/javascript", ".css": "text/css"}


@dataclass
class Launch:
    """One `gpubox ui` run: its port, where it listens (the Host names it answers and its links' names), and its
    token and CSRF secret."""

    port: int
    listen: Listen = field(default_factory=Listen)
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    csrf: str = field(default_factory=lambda: secrets.token_urlsafe(32))

    @cached_property
    def hosts(self) -> frozenset[str]:
        """The Host names this launch answers, and nothing else. Without a port: a request forwarded in from another
        local port carries the forward's port, not this server's (web.host_allowed says why that is still safe)."""
        return frozenset(self.listen.names)

    @property
    def token_cookie(self) -> str:
        """Its cookies' names carry its port: browsers don't keep cookies apart by port, so two launches on one host
        would overwrite each other's session (audit ui.1). The pages read `gpubox_csrf_<their port>`."""
        return f"{TOKEN_COOKIE}_{self.port}"

    @property
    def csrf_cookie(self) -> str:
        return f"{CSRF_COOKIE}_{self.port}"

    def base(self, name: str | None = None) -> str:
        return f"http://{name or self.listen.links[0]}:{self.port}"

    def proxy_base(self) -> str | None:
        """Where scripts and SDKs call /r/ (R30, R31: it answers loopback peers only): this launch's loopback, or None
        under an opt-in bind to one address of this machine, which listens on none."""
        if not ipaddress.ip_address(self.listen.local.strip("[]")).is_loopback:
            return None
        return self.base(LOOPBACK)

    def links(self) -> list[str]:
        """The tokenized links `gpubox ui` prints, one per name a person can open (127.0.0.1 and localhost by
        default): whichever one is opened signs that host in (the session cookie is per host)."""
        return [f"{self.base(n)}/?token={self.token}" for n in self.listen.links]

    def url(self) -> str:
        """The tokenized link this machine's browser opens (the redirect page): a loopback or the bound address, never
        a machine name, which resolution could send to another machine."""
        return f"{self.base(self.listen.local)}/?token={self.token}"


class Sessions:
    """Operator-role sessions for the invoke proxy, one per deployment (and its account and region), held in this
    process's memory only (spec 7), and for /r/ the botocore clients built from each. A session that refreshes itself
    is kept; one that failed is dropped, with its clients."""

    def __init__(self):
        self._lock = threading.Lock()
        self._by_dep: dict[tuple[str, str, str], object] = {}
        self._clients: dict[tuple, Any] = {}  # Clients, and bedrock-runtime clients under a 4-tuple

    def get(self, dep: str, region: str, account: str):
        from botocore.exceptions import BotoCoreError, ClientError

        from gpubox.targets.sagemaker.aws import connect, pin, role_error

        user = UserConfig.load()
        key = (dep, region, account)
        with self._lock:
            if key not in self._by_dep:
                try:
                    aws = connect(user, region=region, deployment=dep, write=True)
                    pin(aws, account, aws.region)  # the deployment's account, before any call
                except (ClientError, BotoCoreError) as e:  # a backstop: connect and pin classify their own
                    raise role_error(e) from e
                self._by_dep[key] = aws
            return self._by_dep[key]

    def clients(self, dep: str, region: str, account: str) -> Clients:
        """The deployment's /r/ clients, built once from get()'s session, under the lock: a boto3 Session isn't
        thread-safe (its clients are), so no request thread ever builds a client from it."""
        from gpubox.invoke.sagemaker import Clients

        aws = self.get(dep, region, account)
        key = (dep, region, account)
        with self._lock:
            if key not in self._clients:
                self._clients[key] = Clients.of(aws)
            return self._clients[key]

    def bedrock(self, dep: str, region: str, account: str, stream: bool = False):
        """The deployment's bedrock-runtime client, built once from get()'s session under the lock (as clients()); a
        stream's has its own read timeout (bedrock.runtime_client)."""
        from gpubox.invoke import bedrock

        aws = self.get(dep, region, account)
        key = (dep, region, account, "bedrock-stream" if stream else "bedrock")
        with self._lock:
            if key not in self._clients:
                self._clients[key] = bedrock.runtime_client(aws, stream)
            return self._clients[key]

    def drop(self, dep: str) -> None:
        with self._lock:
            for key in [k for k in self._by_dep if k[0] == dep]:
                del self._by_dep[key]
            for key in [k for k in self._clients if k[0] == dep]:
                del self._clients[key]


class Forwards:
    """gpubox ui's port-forwards to EKS deployments (portforward.Forwards), made on the first EKS call: kube's import
    loads botocore, which gpubox ui leaves for the first call that needs it. close() ends every one (the UI's exit)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pool = None
        self._closed = False

    def pool(self):
        from gpubox.targets.eks.portforward import Forwards as Pool

        with self._lock:
            if self._pool is None:
                self._pool = Pool()
                if self._closed:
                    self._pool.close()  # a call after the exit opens nothing
            return self._pool

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._pool is not None:
                self._pool.close()


@dataclass(frozen=True)
class Pages:
    """The pages and the dashboard's built assets, read into memory once, so no request's path reaches the disk."""

    consent: str
    playground: str
    app: str  # the dashboard's page (make frontend)
    assets: dict[str, tuple[bytes, str]]  # its built files by name: their bytes and Content-Type
    mark: bytes  # the gpubox mark, which both pages show and use as their icon (GET /mark.png)

    @classmethod
    def load(cls) -> Pages:
        static = resources.files("gpubox.ui").joinpath("static")
        built = static.joinpath("app")
        return cls(
            consent=static.joinpath("consent.html").read_text(encoding="utf-8"),
            playground=static.joinpath("playground.html").read_text(encoding="utf-8"),
            app=built.joinpath("index.html").read_text(encoding="utf-8"),
            assets={
                f.name: (f.read_bytes(), ASSET_TYPES[Path(f.name).suffix]) for f in built.joinpath("assets").iterdir()
            },
            mark=static.joinpath("mark.png").read_bytes(),
        )


@dataclass(frozen=True)
class UiContext:
    """What one app's routes share: the launch, the invoke sessions, the caps (one Limits per app: they are per
    deployment, every surface, R32), the EKS forwards, the page's job runs, this server's renders of the pending plans (P6 T2) and the
    pages."""

    launch: Launch
    sessions: Sessions
    limits: Limits
    forwards: Forwards
    jobs: JobRuns
    renders: Renders
    pages: Pages
