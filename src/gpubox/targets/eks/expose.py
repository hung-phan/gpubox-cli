"""`gpubox expose`: the manifest that puts an EKS deployment behind an AWS load balancer, printed for the person to
review and apply themselves (human, 2026-11-17). gpubox never applies it and never makes a LoadBalancer or Ingress.

The defaults are private: an internal load balancer, TLS on 443, inbound only from source ranges the person fills in
(a placeholder, which the API server or the controller refuses until it is replaced, so an unedited file opens nothing).
Internet-facing is an explicit flag, and then the header says so plainly. The model API has no authentication of its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from gpubox import state
from gpubox.errors import GpuboxError
from gpubox.ledger import Ledger
from gpubox.targets.eks import render, sglang
from gpubox.targets.eks.kube import shown_context

HEALTH_PATH = "/-/healthz"  # Ray Serve's proxy: the path the worker's own readiness probe asks too (render.PROBE)
TLS_PORT = 443
SSL_POLICY = "ELBSecurityPolicy-TLS13-1-2-2021-06"
CIDR, CERT, WAF = "<allowed-source-cidr>", "<certificate-arn>", "<waf-acl-arn>"
LB = "service.beta.kubernetes.io/aws-load-balancer-"
ALB = "alb.ingress.kubernetes.io/"


class Kind(str, Enum):
    NLB = "nlb"
    ALB = "alb"


CLASSES = {
    Kind.NLB: "Service loadBalancerClass service.k8s.aws/nlb",
    Kind.ALB: "IngressClass controller ingress.k8s.aws/alb, IngressClassParams apiVersion elbv2.k8s.aws/v1beta1",
}
BILL = (
    "about $0.0225 an hour (about $16 a month) in us-east-1, plus usage; other regions differ. It bills until you "
    "delete it, even with no traffic."
)


@dataclass(frozen=True)
class Exposure:
    """One deployment's load balancer: the namespace its Services are in, which kind, and its reach."""

    deployment: str
    namespace: str
    context: str
    kind: Kind = Kind.NLB
    internet_facing: bool = False

    @property
    def scheme(self) -> str:
        return "internet-facing" if self.internet_facing else "internal"

    @property
    def name(self) -> str:
        return f"gpubox-{self.deployment}-{self.kind.value}"

    def labels(self) -> str:
        return (
            "    app.kubernetes.io/managed-by: gpubox\n"
            f"    gpubox/deployment: {self.deployment}\n    gpubox/exposure: {self.kind.value}"
        )

    def header(self) -> str:
        ctx = shown_context(self.context)
        what = {
            Kind.NLB: (
                f"a Service of type LoadBalancer, {self.name}: a Network Load Balancer (TLS on {TLS_PORT}, then plain "
                "HTTP to the pods)"
            ),
            Kind.ALB: (
                f"an Ingress, {self.name}, on the existing Service {render.serve_service(self.deployment)}: an "
                f"Application Load Balancer (HTTPS on {TLS_PORT}), with its IngressClass and IngressClassParams"
            ),
        }[self.kind]
        if self.kind is Kind.ALB:
            auth = "Authenticate at the ALB (the auth annotations below are required), restrict the source ranges and attach a WAF."
        else:
            auth = "An NLB cannot authenticate: use `gpubox expose --alb --internet-facing`, or keep the NLB internal."
        lines = [
            f"gpubox expose: {self.deployment}, namespace {self.namespace}, {self.scheme} {self.kind.value.upper()}",
            "gpubox PRINTED this file and did not apply it. Review it, then apply it yourself.",
            "",
            f"Creates: {what}.",
            (
                "Needs: the AWS Load Balancer Controller. EKS Auto Mode has it built in; on another cluster install it "
                f"and use its class name ({CLASSES[self.kind]})."
            ),
            f"Bills: the load balancer, {BILL}",
            "Replace every <...> value before you apply (the API server or the controller refuses the file until you do).",
            f"Apply:  kubectl --context {ctx} apply -f expose.yaml",
            f"Remove: kubectl --context {ctx} delete -f expose.yaml",
            "`gpubox down` does NOT delete this load balancer. Delete it with the line above first, or it keeps billing.",
            (
                "The model API has NO authentication of its own: whoever can reach this load balancer can call the "
                "model and run up its bill. Keep the source ranges tight."
            ),
        ]
        if self.internet_facing:
            lines += [
                "",
                (
                    "WARNING: INTERNET-FACING. Anyone on the internet who can reach this load balancer can call the "
                    "model, unless you add authentication."
                ),
                auth,
            ]
        return "\n".join(f"# {line}".rstrip() for line in lines)

    def nlb(self) -> str:
        """Pods are picked by gpubox's own label and KubeRay's `ray.io/serve`, as its serve Service does (a head it takes
        out of the path is left out), not by the RayCluster's name, which a new cluster at a redeploy changes."""
        return f"""\
apiVersion: v1
kind: Service
metadata:
  name: {self.name}
  namespace: {self.namespace}
  labels:
{self.labels()}
  annotations:
    {LB}scheme: {self.scheme}
    {LB}nlb-target-type: ip
    {LB}ssl-cert: "{CERT}"
    {LB}ssl-ports: "{TLS_PORT}"
    {LB}ssl-negotiation-policy: {SSL_POLICY}
    {LB}healthcheck-protocol: http
    {LB}healthcheck-path: {HEALTH_PATH}
    {LB}healthcheck-port: traffic-port
spec:
  type: LoadBalancer
  loadBalancerClass: eks.amazonaws.com/nlb
  loadBalancerSourceRanges:
    - "{CIDR}"  # one line for each range allowed to call the model
  selector:
    gpubox/deployment: {self.deployment}
    ray.io/serve: "true"
  ports:
    - name: https
      protocol: TCP
      port: {TLS_PORT}
      targetPort: {render.SERVE_PORT}
"""

    def alb(self) -> str:
        listen = (
            f"""'[{{"HTTP": 80}}, {{"HTTPS": {TLS_PORT}}}]'"""
            if self.internet_facing
            else f"""'[{{"HTTPS": {TLS_PORT}}}]'"""
        )
        redirect = f"    {ALB}ssl-redirect: '{TLS_PORT}'\n" if self.internet_facing else ""
        auth = (
            f"""\
    # REQUIRED: authenticate at the ALB before a call reaches the model. Set auth-type, then keep the one idp line
    # that matches and fill it in (OIDC needs a Secret with clientID and clientSecret in this namespace).
    {ALB}auth-type: "<oidc-or-cognito>"
    {ALB}auth-on-unauthenticated-request: authenticate
    # {ALB}auth-idp-oidc: '{{"issuer":"<issuer-url>","authorizationEndpoint":"<url>","tokenEndpoint":"<url>","userInfoEndpoint":"<url>","secretName":"<secret-name>"}}'
    # {ALB}auth-idp-cognito: '{{"userPoolARN":"<user-pool-arn>","userPoolClientID":"<client-id>","userPoolDomain":"<domain>"}}'
    {ALB}wafv2-acl-arn: "{WAF}"
"""
            if self.internet_facing
            else f'    # {ALB}wafv2-acl-arn: "{WAF}"  # optional: attach a WAF web ACL\n'
        )
        return f"""\
apiVersion: eks.amazonaws.com/v1
kind: IngressClassParams
metadata:
  name: {self.name}
  labels:
{self.labels()}
spec:
  scheme: {self.scheme}
---
apiVersion: networking.k8s.io/v1
kind: IngressClass
metadata:
  name: {self.name}
  labels:
{self.labels()}
spec:
  controller: eks.amazonaws.com/alb
  parameters:
    apiGroup: eks.amazonaws.com
    kind: IngressClassParams
    name: {self.name}
---
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: {self.name}
  namespace: {self.namespace}
  labels:
{self.labels()}
  annotations:
    {ALB}scheme: {self.scheme}
    {ALB}target-type: ip
    {ALB}certificate-arn: "{CERT}"
    {ALB}ssl-policy: {SSL_POLICY}
    {ALB}listen-ports: {listen}
{redirect}    {ALB}inbound-cidrs: "{CIDR}"  # comma-separated: every range allowed to call the model
    {ALB}healthcheck-protocol: HTTP
    {ALB}healthcheck-path: {HEALTH_PATH}
    {ALB}healthcheck-port: traffic-port
{auth}spec:
  ingressClassName: {self.name}
  rules:
    - http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: {render.serve_service(self.deployment)}
                port:
                  number: {render.SERVE_PORT}
"""

    def text(self) -> str:
        """The whole file: the header as comments, then the objects."""
        return f"{self.header()}\n---\n{self.nlb() if self.kind is Kind.NLB else self.alb()}"


def for_deployment(dep: str, kind: Kind, internet_facing: bool) -> Exposure:
    """What a deployed EKS Ray Serve app's manifest is filled in from: the ledger's pinned context and namespace."""
    ledger = Ledger(state.ledger_path(dep)).replay()
    if ledger.header is None:
        raise GpuboxError(
            "preflight", "not-deployed", f"{dep} has no deployment on a cluster yet", "gpubox deploy it first"
        )
    if sglang.deployed(ledger):  # a StatefulSet and a headless Service: no Ray Serve Service to put a balancer on
        raise GpuboxError(
            "preflight",
            "expose-sglang",
            f"{dep} is an SGLang deployment: its pods have no Serve Service to put a load balancer on",
            "gpubox invoke --job reaches it from a pod in the cluster",
        )
    return Exposure(dep, ledger.header["namespace"], ledger.header["context"], kind, internet_facing)
