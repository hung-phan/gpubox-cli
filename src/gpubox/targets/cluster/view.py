"""What gpubox approve prints once a gpubox-made cluster's create or delete is done (base.ResultView; M4d)."""

from __future__ import annotations


class ClusterView:
    def lines(self, result: dict) -> list[str]:
        dep = result["deployment"]
        if result["command"] == "deploy":
            return [
                (
                    # trial 22: on a cluster gpubox made, the deploy's plan makes a missing namespace (eks/namespace.py)
                    f"{dep}: the cluster is ready; it bills until gpubox cluster delete -d {dep}. Next: "
                    f"gpubox init --on eks --context {result['context']} -n <namespace> (the deploy makes it if it "
                    "is missing; `default` if they name none)."
                )
            ]
        rec = result["receipt"]
        spent = (
            f" About ${rec['usd_fixed']:.2f} for the cluster's own parts over {rec['hours']} h; its nodes bill on top."
            if "usd_fixed" in rec
            else ""
        )
        return [
            (
                f"{dep}: deleted {len(rec['deleted'])}, kept {len(rec['kept'])} not gpubox's, "
                f"{len(rec['leftovers'])} left; billing stopped.{spent}"
            ),
            *(f"kept {k}" for k in rec["kept"]),
            *(f"warning {e}" for e in rec["errors"]),
        ]
