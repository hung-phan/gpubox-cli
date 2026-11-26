# AWS's HyperPod EKS setup templates vs gpubox's private frame (2026-10-26)

The question: should gpubox create SageMaker HyperPod EKS clusters, as well as use existing ones? If it should, can it
reuse AWS's CloudFormation templates? The human pointed at the console's CloudFormation path
(docs.aws.amazon.com/sagemaker/latest/dg/smcluster-getting-started-eks-console-create-cluster-cfn.html).

Source: `aws/sagemaker-hyperpod-cluster-setup` at commit a2d855b (2026-10-21), cloned read-only into
`oss-study/sagemaker-hyperpod-cluster-setup`. I ran nothing in it. I made no AWS calls. Paths below are relative
to that repo, except `frame.yaml` (= `tests/integration/hyperpod/frame.yaml`) and `hyperpod_frame.py`
(= `tests/hyperpod_frame.py`) in the gpubox m4c-hyperpod worktree. The repo has no docs under `eks/`. The README
(`README.md:1-24`) only lists what the templates manage and links to the AWS guide. I did not read the AWS web page
itself.

## 0. Three facts that shape everything else

1. **Nested templates come from AWS's S3 bucket, not from this repo.** Every nested stack's `TemplateURL` is
   `https://aws-sagemaker-hyperpod-cluster-setup-${Region}-${Stage}.s3...` unless `CustomBucketName` is set
   (e.g. `main-stack-eks-based-template.yaml:1412-1417`). Every Lambda's code and layer come from that same bucket
   (`helm-chart-template.yaml:42-53,100-127`). So the clone shows what AWS published, but a deploy runs whatever is in
   AWS's bucket on that day. The only way to pin a version is to re-host every template and every Lambda zip in your
   own bucket.
2. **Lambda custom resources that run outside the VPC do most of the work.** The repo has 23 Lambda functions.
   Only the observability one has a `VpcConfig` (`observability-template.yaml:1057`). The Helm, cert-manager, FSx CSI,
   inference-operator, task-governance and data-scientist Lambdas all call the Kubernetes API, so they need a
   **public** EKS endpoint. They also fetch from the internet: `helm repo add` from nvidia.github.io and
   aws.github.io, and `git clone` of sagemaker-hyperpod-cli
   (`resources/helm-chart-injector/lambda_function/lambda_function.py:165-186`).
3. **In the end, the HyperPod cluster is a plain `AWS::SageMaker::Cluster`.** A Lambda builds a one-resource
   template from the parameters. The Lambda uploads it to the lifecycle bucket, and a nested stack applies it
   (`resources/hyperpod-cluster-creator/lambda_function/lambda_function.py:393-468,544-548,892-920`, and
   `main-stack-eks-based-template.yaml:1924-1935`). gpubox could put that resource type in its own template directly.

## 1. What the main EKS stack creates by default

`eks/cloudformation/main-stack-eks-based-template.yaml`. It uses `Transform: AWS::LanguageExtensions` (line 2). Each
nested stack is switched by a `Create*Stack` parameter (lines 1118-1194, all default `'true'` except task governance).

| Piece | Default | What it is | Switch / bring-your-own |
|---|---|---|---|
| VPC | on | `10.192.0.0/16` (`:500`), AZ IDs default `use2-az1,use2-az2` (`:504`), so the defaults only work in us-east-2 | `CreateVPCStack=false` + `VpcId` (`:514,1118`) |
| Internet gateway | on, no switch of its own | IGW, attachment, public route table with `0.0.0.0/0 -> IGW` (`vpc-template.yaml:32-71`) | only by `CreateVPCStack=false` |
| Public subnets | on | one per AZ, `MapPublicIpOnLaunch: true` (`vpc-template.yaml:79-109`, and the same for AZs 2-5) | only by `CreateVPCStack=false` |
| NAT gateway + Elastic IP | on | one NAT in public subnet 1 (`vpc-template.yaml:344-379`) | only by `CreateVPCStack=false`. `NatGatewayIds` (`:518`) is dead in that mode, see below |
| Private subnets | on | per AZ, a big HyperPod subnet in an extra VPC CIDR (`AWS::EC2::VPCCidrBlock`, `private-subnet-template.yaml:106-152`) and a `/24` EKS subnet tagged `kubernetes.io/role/internal-elb` (`:154-195`). The HyperPod route tables get **`0.0.0.0/0 -> NAT` with no condition** (`:240-252`) | the stack exists only when `CreateVPCStack=true` (`main:1236-1239`). Otherwise pass `PrivateSubnetIds`, `EksPrivateSubnetIds` and both route-table lists (`:534-546,602`) |
| Security group | on | no ingress except from itself, Lustre 988 and 1018-1023 from itself, **egress `0.0.0.0/0`** (`security-group-template.yaml:21-128`, egress at `:70-73`). Given `SecurityGroupId`, it **adds these rules to your existing group** (`:15-20`) | `CreateSecurityGroupStack=false` + `SecurityGroupIds` (`main:538,1125`) |
| VPC endpoints | S3 gateway only | on the private and EKS route tables (`s3-endpoint-template.yaml:50-95`). Interface endpoints exist only for lambda and sqs, and only for restricted instance groups (`rig-endpoint-template.yaml:33,59` and `main:1589-1626`), and for APS and Grafana with observability on (`observability-template.yaml:267,291`) | `CreateS3EndpointStack=false` (`main:1146`) |
| EKS cluster | on | `${prefix}-eks`, k8s 1.34 (`:526`), `API_AND_CONFIG_MAP`, all five control-plane log types on (`eks-template.yaml:51-81`). **The endpoint access mode is never set** (`:66-70`), so EKS's default applies: a public endpoint open to `0.0.0.0/0` and no private endpoint. No parameter changes this | `CreateEKSClusterStack=false` + `EKSClusterName` (`main:530,1132`) |
| EKS add-ons | on with the EKS stack | vpc-cni, kube-proxy, coredns, eks-pod-identity-agent (`eks-template.yaml:83-116`) | come with the EKS stack |
| IAM | on | EKS cluster role (`eks-template.yaml:28-50`). The HyperPod node execution role: `AmazonSageMakerClusterInstanceRolePolicy` plus CNI, ECR and pod-identity actions, scoped per subnet and per SG (`sagemaker-iam-role-template.yaml:212-660`). A Helm Lambda role with an EKS access entry for **`AmazonEKSClusterAdminPolicy`, left in place after create** (`helm-chart-template.yaml:60-97`). A cluster-creator Lambda role with `iam:PassRole` and `sagemaker:CreateCluster`/`DeleteCluster`/`UpdateCluster` (`hyperpod-cluster-template.yaml:325-410`). A role for `BatchAdd/DeleteClusterNodes` (`:271-323`). Inference roles (ALB controller, KEDA, gated download) by default, see "inference" below | `CreateSageMakerIAMRoleStack=false` + `SageMakerIAMRoleName` (`main:598,1160`) |
| S3 | on | a lifecycle-script bucket and an access-logs bucket, SSE-S3, public access blocked, TLS-only policy (`s3-bucket-template.yaml:8-117`) | `CreateS3BucketStack=false` + `S3BucketName` (`main:550,1139`) |
| Lifecycle script | on | a Lambda copies `base-config` from **GitHub `main`, unpinned** into the bucket (`lifecycle-script-template.yaml:11-14,150-175`). The main stack doesn't pass `GithubFolderUrl`, so it can't be pinned (`main:1627-1648`) | `CreateLifeCycleScriptStack=false` + `OnCreatePath` (`main:606,1153`) |
| FSx for Lustre | **on** | PERSISTENT_2, 1200 GiB, 250 MB/s/TiB, LZ4 (`main:963-985`), plus a Lambda that installs the FSx CSI driver through the k8s API (`main:2081-2184`) | `CreateFsxStack=false` (`:1188`), or `FsxFileSystemId` (`:986`) |
| Helm chart | on | sagemaker-hyperpod-cli `helm_chart/HyperPodHelmChart` at a pinned commit (`helm-chart-template.yaml:137-141`). The default operators include mlflow, training operators, NVIDIA/Neuron/EFA device plugins, MPI, health-monitoring agent, deep health check, job auto-restart and patching (`main:567-571`). Installed by the out-of-VPC Lambda | `CreateHelmChartStack=false` (`:1167`). **Not allowed with a new EKS cluster plus HyperPod** (`main:1268-1280`) |
| Inference operator | **on** (`EnableHPInferenceFeature=true`, `:422`) | cert-manager (`:1302-1305,1959`), subnet tagging (`:2185`), a TLS-certificate bucket, ALB controller / KEDA / gated-download IAM roles, service accounts, the inference Helm chart (`:2210-2282` and `inference-operator-main-stack-template.yaml:64-160`) | `EnableHPInferenceFeature=false` |
| Observability, training operator, task governance, data-scientist roles, tiered KV cache | off | (`:436,443,1181,835` and `:2637-2786`) | their flags |
| HyperPod cluster | on | `hp-cluster` (`:580`), `NodeRecovery=Automatic` (`:584`), `NodeProvisioningMode` empty, i.e. not continuous (`:591`), autoscaler `None` (`:616`) | `CreateHyperPodClusterStack=false` (`:1174`) |
| Instance groups | **none** | `InstanceGroupSettings1..20` default `'[]'` (`:623-782`). The console fills them in. The Lambda adds the execution role and lifecycle config to each group (`lambda_function.py:72-160`) | JSON strings |

## 2. Can it build a cluster with no public subnet, no IGW and no NAT?

**Not with `CreateVPCStack=true`.** That path always creates the IGW, the public subnets with auto-assigned public
IPs, the EIP and the NAT (`vpc-template.yaml:32-379`). It also routes every HyperPod subnet to the NAT
(`private-subnet-template.yaml:240-252`). None of these has a switch of its own.

**With `CreateVPCStack=false` the stack adds no IGW or NAT. But it still makes the EKS API public, and it depends on
that.**

- With `CreateEKSClusterStack=true`, the new EKS cluster's endpoint is public to `0.0.0.0/0` (`eks-template.yaml:66-70`).
  You could make it private after the stack is up (an EKS `UpdateClusterConfig`). Every later stack update or
  delete that touches a k8s-side custom resource would then fail. Those resources are Helm, FSx CSI, cert-manager
  and inference. Their Lambdas run outside the VPC, and they could no longer reach the API.
- With `CreateEKSClusterStack=false` and an existing private EKS cluster, you must disable every k8s-side stack:
  `CreateHelmChartStack=false`, `CreateFsxStack=false` and `EnableHPInferenceFeature=false`. `CreateHelmChartStack=false`
  is allowed here, because the guard at `main:1268-1280` only acts when the stack creates EKS itself. You must bring
  the subnets, the SG and the route tables. Set `CreateSecurityGroupStack=false` too, or the stack adds `0.0.0.0/0`
  egress to your SG. Disable `CreateS3EndpointStack` if you already have an S3 gateway on those route tables, so
  the two don't clash.
- AWS's stack then builds only the S3 bucket, the node role and the `AWS::SageMaker::Cluster`. It builds them all
  through Lambdas loaded from AWS's bucket. You must provide everything else that makes a private cluster work. That
  means the interface endpoints and the private EKS endpoint. It also means the HyperPod chart installed from inside
  the network, and images the nodes can pull without internet. AWS's templates make none of these. Their nodes pull
  public images through the NAT.

Four pieces force public reachability. The first is `VPCStack`, which makes the IGW, the NAT, the EIP and the public
subnets. The second is the private-subnet default route to the NAT. The third is the EKS endpoint's unset access
mode. The fourth is the design choice to run kubectl and Helm from Lambdas outside the VPC. The deploy-time fetches
from GitHub need internet too, but only from the Lambdas, not from the VPC. Those fetches are the lifecycle scripts
from `main` and the Helm repos.

## 3. Compared with gpubox's frame

gpubox's frame (`frame.yaml:1-7` and `hyperpod_frame.py:1-15`) has:

- a VPC with two private subnets and `MapPublicIpOnLaunch: false` (`frame.yaml:20-56`).
- one SG whose only ingress is from itself.
- an S3 gateway whose endpoint policy allows only the frame's prefixes and the ECR layer bucket (`:99-131`).
- 11 interface endpoints (`hyperpod_frame.py:42-43` and `frame.yaml:132-274`).
- an SSM-only t3.nano as the way to the API (`:275-316`).
- EKS with `EndpointPublicAccess: false` (`:331-352`).
- the node role (`:353-413`).

The driver does the rest:

- creates the add-ons (`hyperpod_frame.py:47`).
- mirrors every chart image by digest into per-session ECR repositories.
- installs the HyperPod chart at a pinned tag and commit with a short value set (`:73-90`).
- calls `CreateCluster` through boto3 (`:291-299`).
- installs KubeRay and the task-governance add-on (`:48`).

`private_problems` (`hyperpod_frame.py:111-148`) rejects any IGW, NAT, EIP, route out of the VPC, public-IP subnet,
`role/elb` tag or public EKS endpoint.

| Frame piece | Could AWS's template replace it? | What would be lost |
|---|---|---|
| VPC, subnets, route table | Only `VPCStack` + `PrivateSubnetStack`, and they always come with an IGW, NAT and public subnets | everything: `private_problems` would flag the IGW, the NAT, the EIP, the 0/0 routes and `MapPublicIpOnLaunch: true` |
| SG | `security-group-template.yaml` is close (self-only ingress) | it adds `0.0.0.0/0` egress (harmless with no route out, but it would fire later if someone adds a NAT) |
| S3 gateway | `s3-endpoint-template.yaml` | the frame's endpoint policy: AWS's endpoint has no policy, so any bucket is reachable |
| 11 interface endpoints, SSM instance | no: AWS has nothing like them | the whole private path |
| EKS cluster + add-ons | `eks-template.yaml` | the private endpoint (AWS's is public to the world) and `AuthenticationMode: API` (AWS keeps the aws-auth ConfigMap) |
| Node role | `sagemaker-iam-role-template.yaml`: same actions, scoped tighter (per subnet and SG ARNs) | nothing, and it is arguably better. But it is a nested stack from AWS's bucket, with its own resource-name prefix |
| Lifecycle script | `lifecycle-script-template.yaml` | pinning: it copies GitHub `main` at create time |
| HyperPod chart + image mirror | `helm-chart-template.yaml` | the mirror, because AWS pulls the images over the NAT. Also the short value set, because AWS's default enables mlflow, training, MPI, EFA and Neuron. Also a cluster-admin access entry that stays behind |
| `CreateCluster` | `hyperpod-cluster-template.yaml` | nothing about security, but a Lambda now sits between gpubox and the call |

In short: only the node role, the bucket and the cluster call could be swapped for AWS's templates without losing a
security property. Each one is a few lines in gpubox's own template.

## 4. Product design options

Every option must meet these rules: real AWS, one cluster per test run, and a private VPC with no public subnets.
Nothing is public, and a teardown check runs after every test. gpubox's existing patterns:

- `gpubox bootstrap print` prints a template and the commands for an admin to apply (`src/gpubox/bootstrap/gpubox.yaml`,
  `cli.py:2941`).
- The gpubox operator role is narrow (bucket + three roles). It can't create VPCs, IAM roles or EKS clusters.
- M4c already finds and uses an existing HyperPod cluster with read-only calls.

### A. `gpubox hyperpod create` wraps AWS's main stack with private parameters, plus gpubox's endpoint stack

- **What it creates.** For a private result it must set `CreateVPCStack/SecurityGroup/EKSCluster/HelmChart/Fsx/S3Endpoint=false` and
  `EnableHPInferenceFeature=false` (section 2). gpubox must still build the VPC, the endpoints, a private EKS cluster, the
  add-ons, the image mirror and the chart. Those pieces are the frame. AWS's stack then adds only the bucket, the node role and
  the cluster, through Lambdas from AWS's bucket.
- **Bills.** The frame's items (see C), plus 2-3 small Lambda runs and an extra S3 bucket.
- **Card.** The frame's items, plus "a CloudFormation stack from AWS's bucket, version not pinned".
- **Teardown.** Delete AWS's stack (its nested cluster stack deletes the cluster), then gpubox's stack. There are two
  stacks to order and verify.
- **IAM.** Everything C needs, plus `lambda:CreateFunction`/`PublishLayerVersion`, reads of AWS's template bucket, and
  `iam:PassRole` to Lambda roles.
- **Test.** Possible, since the private mode passes `private_problems` on gpubox's stack, but the run depends on
  AWS's bucket content that day.
- **Verdict.** It adds a dependency and saves nothing. Rejected.

### B. gpubox prints AWS's create-stack command for the user to run

- **What it creates.** AWS's default stack: public. A private variant only works on a VPC and EKS cluster the user
  already has (section 2), so it doesn't solve "create".
- **Bills.** AWS's defaults: the NAT gateway (hourly + per GB), FSx 1200 GiB (per GiB-month, from creation), the EKS
  control plane (hourly), control-plane logs, the instances.
- **Card.** None. The user runs it outside gpubox, so gpubox can only print a warning.
- **Teardown.** The user deletes the stack. The access-logs bucket may need emptying first (not checked).
- **IAM.** Admin-like: VPC, IAM, EKS, FSx, Lambda, SageMaker.
- **Test.** It **can't be covered under the rules**: the default creates an IGW, a NAT and a public EKS API.
- **Verdict.** Cheapest to write, but it breaks "nothing public". At most, a docs line: "made a cluster with AWS's
  console or quick setup? `gpubox deploy --on eks` uses it as it is."

### C. `gpubox hyperpod create`/`delete` from gpubox's own private template (recommended)

- **What it creates.** The frame, promoted to the product:
  - the template keeps the VPC, the scoped S3 gateway, the 11 endpoints, the private EKS cluster and the node role.
  - add-ons become `AWS::EKS::Addon` resources, as AWS's `eks-template.yaml:83-116` does.
  - the SSM forwarder becomes optional. It is how the person's machine reaches the API.
  - the driver steps (mirror, chart, `CreateCluster`, KubeRay) move from `tests/hyperpod_frame.py` into `src/`.

  It is almost all code that already exists and that ran for real.
- **Bills.** Every item hourly, from the catalog, as M4c's money lines already do:
  - the instance groups. The person picks types and counts.
  - the EKS control plane.
  - 11 interface endpoints × 1 AZ (per endpoint-hour + per GB).
  - the t3.nano SSM instance, if kept.
  - ECR storage for the mirrored images.
  - CloudWatch logs.

  No NAT, no FSx, no EIP.
- **Card.** Each resource and its hourly cost, the total per hour, the region and AZ, and the teardown command. The
  card also says "nothing public: no internet gateway, NAT or public IP, private EKS API". Same shape as the deploy
  card.
- **Teardown.** `gpubox hyperpod delete` does what the reaper does today (`hyperpod_frame.py:9-11`): `DeleteCluster`
  and wait, then delete the stack, then the ECR repositories. Afterwards it checks by tag that nothing is left, and
  says what is.
- **IAM.** This needs admin-level actions: `ec2:CreateVpc`/subnets/endpoints, `eks:CreateCluster`, `iam:CreateRole` and
  `iam:PassRole` (the EKS and node roles), `sagemaker:CreateCluster`/`UpdateCluster`/`DeleteCluster`, ECR repository
  create and push, `cloudformation:*` on its own stack. That is far beyond the gpubox operator role.

  So `create` runs on the person's own (admin) session, the way `bootstrap` is applied by an admin today. The
  operator role is not widened. The cheaper half-step is `gpubox hyperpod print`: the template plus the ordered
  commands, like `bootstrap print`. But the chart and mirror steps need gpubox code reaching the private API through
  the forward, so `print` alone can't finish the job.
- **Test.** The frame test is this test: one cluster per test run, us-east-1, the test account. The first assertion
  stays `private_problems(product template) == []`. After teardown, nothing is left by tag. Unit tests check the pure
  request builders against recorded API shapes, as they do now.
- **Verdict.** This is the smallest option that meets both "create" and "nothing public". AWS's templates help only as
  a reference: copy `sagemaker-iam-role-template.yaml`'s subnet- and SG-scoped node policy into the product template.

### Use an existing cluster

This is M4c as built: no change. Clusters made by AWS's console or stack work as they are (lookup by
`Orchestrator.Eks.ClusterArn`). Their EKS endpoint is public and their nodes use a NAT. That is the owner's choice.
gpubox adds nothing public on top of it.

## Recommendation

Build C:

- `gpubox hyperpod create` and `delete`, run on the person's own admin session behind a consent card, with no change
  to the operator role.
- built from `frame.yaml` and `hyperpod_frame.py`, moved into `src/`.
- tested by the existing per-run private frame test, with `private_problems` run on the product template.
- with "use an existing cluster" staying exactly as M4c.

Do not wrap or print AWS's main stack. Its private mode leaves only three resources of value. It also runs a
public-endpoint, internet-fetching Lambda design from a bucket gpubox can't pin.

Not checked: the AWS web page itself, and whether AWS's access-logs bucket blocks stack delete. Also not checked: the
exact hourly prices. The card would take the prices from the catalog. No sizing or ML question came up, so ml-review
wasn't needed.
