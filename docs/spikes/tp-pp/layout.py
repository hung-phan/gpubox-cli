"""Spike: set the live RayService's LLM layout (tensor parallel, pipeline parallel, copies) by patching only
serveConfigV2 from serve-orig.yaml, wait until Serve runs it, then bench 1, 16 and 64 clients; results to results.jsonl.
usage: layout.py <tp> <pp> <copies>   (env: MODEL, the hold's KUBECONFIG)"""
import json, os, subprocess, sys, time
import yaml

tp, pp, copies = map(int, sys.argv[1:4])
label = f"{copies}x(TP{tp}xPP{pp})"
ns, k = "gpubox-test", ["kubectl", "-n", "gpubox-test"]
dep = os.environ["MODEL"]  # the deployment: other RayServices may share the namespace
rs = f"rayservice.ray.io/gpubox-{dep}"
head = next(p for p in subprocess.check_output([*k, "get", "pods", "-o", "name", "-l", f"gpubox/deployment={dep}"],
                                               text=True).split() if "head" in p)
cfg = yaml.safe_load(open("serve-orig.yaml"))
c = cfg["applications"][0]["args"]["llm_configs"][0]
kw = c["engine_kwargs"]
kw["tensor_parallel_size"] = tp
kw.pop("pipeline_parallel_size", None)
if pp > 1:
    kw["pipeline_parallel_size"] = pp
a = c["deployment_config"]["autoscaling_config"]
a.update(min_replicas=copies, initial_replicas=copies, max_replicas=copies)
# a full cluster can't roll: Serve keeps the old copy's GPUs until the new copy runs, so drop the app first
empty = {**cfg, "applications": []}
subprocess.run([*k, "patch", rs, "--type", "merge", "-p", json.dumps({"spec": {"serveConfigV2": yaml.safe_dump(empty)}})],
               check=True)
for _ in range(60):
    if "SERVE_REPLICA" not in subprocess.run([*k, "exec", head, "-c", "ray-head", "--", "ray", "list", "placement-groups",
                                              "--filter", "state=CREATED"], capture_output=True, text=True).stdout:
        break
    time.sleep(10)
patch = {"spec": {"serveConfigV2": yaml.safe_dump(cfg, sort_keys=False)}}
subprocess.run([*k, "patch", rs, "--type", "merge", "-p", json.dumps(patch)], check=True)
t0 = time.monotonic()
time.sleep(30)
while True:  # RUNNING with every replica of the new config up; DEPLOY_FAILED stops
    st = subprocess.run([*k, "exec", head, "-c", "ray-head", "--", "serve", "status"], capture_output=True,
                        text=True).stdout
    if "DEPLOY_FAILED" in st or "UNHEALTHY" in st:
        print(json.dumps({"label": label, "failed": st[-1500:]}), flush=True)
        open("results.jsonl", "a").write(json.dumps({"label": label, "failed": st[-600:]}) + "\n")
        sys.exit(1)
    doc = yaml.safe_load(st) or {}
    app = next(iter((doc.get("applications") or {}).values()), {})
    deps = app.get("deployments") or {}
    llm = [d for n, d in deps.items() if "Server" in n]
    up = sum(d.get("replica_states", {}).get("RUNNING", 0) for d in llm)
    others = sum(sum(v for s, v in d.get("replica_states", {}).items() if s != "RUNNING") for d in llm)
    if app.get("status") == "RUNNING" and up == copies and others == 0:
        break
    if time.monotonic() - t0 > 2400:
        print(json.dumps({"label": label, "failed": "not running in 40 min", "status": st[-800:]}), flush=True)
        sys.exit(1)
    time.sleep(20)
ready_s = round(time.monotonic() - t0)
print(f"{label}: running after {ready_s} s", flush=True)
svc = rs.replace("rayservice.ray.io/", "svc/") + "-serve-svc"
pf = subprocess.Popen([*k, "port-forward", "--address", "127.0.0.1", svc, "18081:8000"], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL)  # its own forward: a new layout can move the proxies
time.sleep(5)
for clients, secs in ((1, 120), (16, 180), (64, 180)):
    out = subprocess.check_output([sys.executable, "bench.py", "18081", str(clients), str(secs), label], text=True)
    r = json.loads(out.strip().splitlines()[-1]) | {"ready_s": ready_s}
    print(json.dumps(r), flush=True)
    open("results.jsonl", "a").write(json.dumps(r) + "\n")
pf.terminate()
