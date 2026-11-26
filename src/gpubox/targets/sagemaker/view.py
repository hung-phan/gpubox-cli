"""What gpubox approve prints once a SageMaker apply is done (base.ResultView), for an endpoint and a training run."""

from __future__ import annotations

from gpubox import bench
from gpubox.phases import warm_note
from gpubox.targets.sagemaker.card import idle_line
from gpubox.targets.sagemaker.lifecycle import LATE_WAKE_UNDONE
from gpubox.targets.training_view import training_lines


class SageMakerView:
    """deploy, down (a training run's too), idle and benchmark have their own lines; a training run's train and stop
    are training_lines'; any other command (start, stop) prints the copies it left."""

    def lines(self, result: dict) -> list[str]:
        command = result["command"]
        if command == "deploy":
            return self._deploy(result)
        if command == "down":
            return self._down(result)
        if command == "idle":
            return self._idle(result)
        if command == "benchmark":
            return bench.run_lines(result)
        return training_lines(result) or self._copies(result)

    @staticmethod
    def _deploy(result: dict) -> list[str]:
        dep, lo = result["deployment"], result.get("min_copies", 0)
        idle = (
            warm_note((lo, result["max_copies"]), result.get("per_instance", 1))
            if lo
            else "It scales to zero when idle"
        )
        return [
            (
                f"{dep} is serving on {result['instance_type']}. Try: gpubox invoke -d {dep} --data '<json>', "
                f"or open gpubox ui. {idle}; gpubox down removes it."
            ),
            # a model prefix kept or left by the deploy's release
            *(f"warning: {w['message']}" for w in result.get("warnings", [])),
        ]

    @staticmethod
    def _down(result: dict) -> list[str]:
        rec = result["receipt"]
        usd = rec["usd_upper_bound"]
        # Task 17A: priced at its max instances, plus the extra one for an update; a receipt from before has no `instances`
        many = rec.get("instances", 1)
        at = f" priced at most {many} instances (a ceiling)" if isinstance(many, int) and many > 1 else ""
        if rec.get("update_hours"):  # the extra instance, priced only while an update in place could run it
            at += f", plus {rec['update_instances']} more for the {rec['update_hours']} hours an update could run"
        basis, shared = f"{rec['endpoint_hours']} endpoint hours{at}", " (shared)"
        cost, bound, tail = ("$" + format(usd, ".4f") if usd is not None else "unknown"), "upper bound, ", ""
        if jobs := rec.get("training_jobs"):  # a training run's (Task 10): its jobs' billed seconds; its outputs stay
            basis, shared = f"{sum(j['billable_s'] or 0 for j in jobs)} s billed by {len(jobs)} training job(s)", ""
            if n := rec.get("jobs_not_priced"):  # a sum that leaves a job out is no upper bound
                priced = rec.get("usd_priced")
                cost = f"at least ${priced:.4f}" if isinstance(priced, (int, float)) else "unknown"
                bound, tail = "", f"; {n} training job(s) not priced, so this is not an upper bound"
        return [
            (
                f"{result['deployment']} is down: {len(rec['deleted'])} removed, {len(rec['kept'])} kept{shared}, "
                f"{len(rec['leftovers'])} left. Cost: {cost} ({bound}{basis}){tail}."
            ),
            *[f"kept: {k['reason']}" for k in rec["kept"] if k["kind"] == "runs"],
            *[f"warning {w['code']}: {w['message']}" for w in rec["warnings"]],  # lineage is one warning, a count
        ]

    @staticmethod
    def _idle(result: dict) -> list[str]:
        lo, hi = result["min_copies"], result["max_copies"]
        head = f"{result['deployment']}: idle {result['idle']} done; min copies {lo}, max copies {hi}."
        if result["idle"] == "off":
            return [
                (
                    f"{head} {'One copy stays' if lo == 1 else f'{lo} copies stay'} up around the clock and "
                    f"{'bills' if lo == 1 else 'bill'} until gpubox idle on, gpubox stop or gpubox down."
                )
            ]
        tail = idle_line(
            {"command": "idle", "idle_tail": result.get("idle_tail"), "idle_from": result.get("idle_from")}
        )
        window = " with a fresh warm window" if result.get("warm_s") else ""
        return [f"{head} It scales to zero when idle{window}.", *([tail] if tail else [])]

    @staticmethod
    def _copies(result: dict) -> list[str]:
        command, n = result["command"], result["copies"]
        idle = idle_line({"command": command, "idle_tail": result.get("idle_tail")})
        if command == "start" and result.get("idle") == "off":
            idle = None  # always warm: nothing releases the copy on a tail
        if "instance_release_s" in result:  # a stop: managed instance scaling releases the instance later
            idle = (
                f"billing stops: its instance goes in about {result['instance_release_s'] / 60:.0f} min "
                "(managed instance scaling)"
            )
        # Task 18, R3: a call's wake got in as the stop capped it, and was undone
        undone = [LATE_WAKE_UNDONE] if result.get("late_wake_undone") else []
        warned = [f"warning: {w['message']}" for w in result.get("warnings", [])]  # a start's copy not held (fix 8)
        return [
            f"{result['deployment']}: {command} done; {n} {'copy' if n == 1 else 'copies'} now.",
            *([idle] if idle else []),
            *undone,
            *warned,
        ]
