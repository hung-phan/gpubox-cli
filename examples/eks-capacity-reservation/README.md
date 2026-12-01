# A GPU app on EKS, on your capacity reservation

You hold an EC2 On-Demand Capacity Reservation (ODCR) for GPU nodes, for example p4d.24xlarge in one zone. This
example makes a private EKS Auto Mode cluster whose GPU pools launch into that reservation first, then serves a chat
LLM (vLLM on Ray Serve LLM) on a node from it.

## 1. Find your reservation

```bash
aws ec2 describe-capacity-reservations --region us-east-1 \
  --query 'CapacityReservations[].[CapacityReservationId,InstanceType,AvailabilityZone,State,AvailableInstanceCount]'
```

gpubox takes a reservation that is `active`, for `Linux/UNIX`, for a g or p GPU type, and in a zone EKS can use. It
refuses any other (`--capacity-reservation: cr-... is ...`) before it makes anything. A `targeted` reservation is
used only by launches that name it, so it is the usual kind here; gpubox names it.

## 2. Make the cluster

```bash
gpubox cluster create --name gpu --capacity-reservation cr-<your reservation>
gpubox approve -d gpu-<hex6>     # shows the plan again: type yes; about 20 minutes
```

`--capacity-reservation` (repeatable, each ID once) adds the NodeClass `gpubox-gpu`: Auto Mode's `default` NodeClass
plus your reservations. The GPU pools (`gpubox-gpu`, `gpubox-gpu-mixed`) use it, and launch into the reservation
first (capacity type `reserved`), then on-demand (and spot on the mixed pool). It does not work with `--no-gpu`.

The cluster's zones always include the reservation's zone, and gpubox puts a private subnet there. With `--vpc`, one
of your `--subnets` must be in that zone (else `no private subnet picked in <zone>`).

What the plan says it bills: the cluster itself (about $0.40/h: EKS, a NAT per zone, the SSM instance, the GCS
cache, KubeRay's CPU node) until `gpubox cluster delete`. The reservation is not on that bill: you already pay for it,
whether or not a node uses it. A node in it adds Auto Mode's fee (12% of the node's EC2 rate) while it runs. With a
reservation named, Auto Mode stops using open reservations on its own for every NodeClass in this cluster.

Then hold the tunnel to the cluster's private API (127.0.0.1 only, no bill) and get the context:

```bash
gpubox cluster tunnel -d gpu-<hex6> &
gpubox status -d gpu-<hex6>      # the context: the cluster's ARN
gpubox doctor --context <ctx> -n <namespace>
```

## 3. Serve a chat model on a node of the reservation

```bash
cp -r examples/eks-capacity-reservation my-app && rm my-app/gpubox.toml
gpubox init Qwen/Qwen3-0.6B --on eks --context <ctx> -n <namespace> --instance-type p4d.24xlarge --dir my-app
cd my-app
gpubox bootstrap print --eks        # your admin applies it once: this deployment's Pod Identity role
gpubox plan                         # it reads the cluster; no price line
gpubox deploy                       # exits 3: it waits for your approval
gpubox approve                      # shows the plan again: type yes
gpubox invoke --file examples/chat.json   # through a port-forward on 127.0.0.1
```

`--instance-type` is your reservation's type: it writes `"node.kubernetes.io/instance-type"` in
`[eks.node_selector]`, so the worker asks for that type and Karpenter takes it from the reservation. A p4d.24xlarge
bills whole, so gpubox starts two copies of the model (4 GPUs each) on the one node; `[scale] max` changes that (see [eks-all-settings](../eks-all-settings/)).

Check that the node came from the reservation:

```bash
kubectl get nodes -L karpenter.sh/capacity-type -L node.kubernetes.io/instance-type   # reserved, p4d.24xlarge
aws ec2 describe-instances --instance-ids <node's instance ID> \
  --query 'Reservations[].Instances[].CapacityReservationId'                           # cr-<your reservation>
```

When the reservation has no free instance, the pool launches on-demand instead (it bills the on-demand rate).

## 4. Tear down

```bash
gpubox down                         # exits 3: then gpubox approve
gpubox cluster delete -d gpu-<hex6> # then gpubox approve; cluster-in-use until each app is down
```

`gpubox down` keeps the admin-made `gpubox-eks-<ID>` role and its Pod Identity association; your admin removes them.
`gpubox cluster delete` deletes what gpubox made, the NodeClass with it. Your reservation outlives the cluster: gpubox
never makes, changes or cancels it, and it bills until it ends or you cancel it (`aws ec2 cancel-capacity-reservation`).

## On a real run

On 2026-11-10 in us-east-1, with a targeted p4d.24xlarge reservation in one zone: the cluster took about 20 minutes.
The deploy took 16 minutes from approval on a new node: 7 for the node to launch (it came up `reserved`, its
instance's `CapacityReservationId` the reservation's), 1.5 to pull the image, 5 for vLLM to start both copies, then
the smoke call. The answer to `Say hi`: `Hello! How can I help you today?` (with Qwen3's reasoning beside it).
`gpubox down` took 1.5 minutes. The reservation was still active, with the same count, after `cluster delete`.
