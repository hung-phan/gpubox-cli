// The foreign EKS cluster (human 2026-11-17): a private EKS Auto Mode cluster made the way a person's own admin would
// make it, not by gpubox, so gpubox's first-user trial meets "someone else's" cluster. Test harness only: not shipped
// (pyproject ships infra/bin and infra/lib), driven by tests/harness/foreign_eks.py (docs/verification.md, Foreign EKS).
//
// What gpubox's "made by gpubox" checks must not match: no gpubox:* tag; the stack and cluster are
// foreign-eks-<run>, never gpubox-<deployment> (targets/cluster/spec.made_by_gpubox); no gpubox ledger names it.
// The harness's own tags (test:harness, test:run) let the reaper find it (tests/reaper/reap.py foreign_eks_stacks).
//
// High-level constructs with their defaults, as infra/lib: ec2.Vpc (2 AZs, as an env-agnostic stack gets), one NAT
// (the account's Elastic IPs are shared with the cluster tiers), the nodes in the private subnets; eks-v2's Auto Mode
// cluster with its own roles and creator admin; the API endpoint private only, reached through an SSM port-forward on
// 127.0.0.1 (infra/lib/ssm-host.ts, gpubox's own host). Auto Mode has the Pod Identity agent built in: no add-on.
import { App, BootstraplessSynthesizer, CfnOutput, Fn, Stack, Tags } from 'aws-cdk-lib';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as eks from 'aws-cdk-lib/aws-eks-v2';
import * as iam from 'aws-cdk-lib/aws-iam';
import { SsmHost } from '../lib/ssm-host.ts';

export const TEAM_GROUP = 'ml-team'; // the Kubernetes group the team role maps to (one Role in gpubox-test)
export const VERSION = '1.36'; // standard support until 2027-08 (eks describe-cluster-versions, 2026-11-17)

export interface ForeignProps {
    /** the harness's run ID (8 hex): the stack and cluster are foreign-eks-<run> */
    readonly run: string;
    /** the ARN of the role the admin profile assumes: the only principal that may assume the team role */
    readonly admin: string;
}

export function foreignStack(app: App, props: ForeignProps): Stack {
    const name = `foreign-eks-${props.run}`;
    const stack = new Stack(app, 'ForeignEks', {
        stackName: name,
        synthesizer: new BootstraplessSynthesizer(), // a plain template: no CDK bootstrap stack, roles or assets
        analyticsReporting: false,
        description: 'gpubox test harness: a private EKS cluster gpubox did not make (tests/harness/foreign_eks.py)',
    });
    Tags.of(stack).add('test:harness', 'foreign-eks');
    Tags.of(stack).add('test:run', props.run);

    const vpc = new ec2.Vpc(stack, 'Vpc', {
        natGateways: 1,
        gatewayEndpoints: { S3: { service: ec2.GatewayVpcEndpointAwsService.S3 } },
    });
    // no subnet offered to internet-facing load balancers (eks-v2 tags the public ones): nothing public, ever
    for (const s of vpc.publicSubnets) Tags.of(s).remove('kubernetes.io/role/elb', { priority: 200 });
    const sg = new ec2.SecurityGroup(stack, 'ApiSg', { vpc, description: 'EKS API, reached from the SSM host only' });
    sg.addIngressRule(sg, ec2.Port.HTTPS, 'the SSM host to the private API');
    const cluster = new eks.Cluster(stack, 'Eks', {
        clusterName: name,
        version: eks.KubernetesVersion.of(VERSION),
        vpc,
        vpcSubnets: [{ subnetType: ec2.SubnetType.PRIVATE_WITH_EGRESS }],
        securityGroup: sg,
        endpointAccess: eks.EndpointAccess.PRIVATE,
    });
    const host = new SsmHost(stack, 'SsmHost', { vpc, securityGroup: sg });

    // the team member: assumable by the admin role alone; reads only what gpubox's plan reads on AWS (eks.md)
    const team = new iam.Role(stack, 'Team', {
        roleName: `${name}-team`,
        assumedBy: new iam.ArnPrincipal(props.admin),
    });
    team.addToPolicy(
        new iam.PolicyStatement({
            actions: ['eks:DescribeCluster', 'eks:ListPodIdentityAssociations'],
            resources: [cluster.clusterArn],
        }),
    );
    team.addToPolicy(
        new iam.PolicyStatement({
            actions: ['eks:DescribePodIdentityAssociation'],
            resources: [
                Fn.sub(
                    'arn:${AWS::Partition}:eks:${AWS::Region}:${AWS::AccountId}:podidentityassociation/' + name + '/*',
                ),
            ],
        }),
    );
    team.addToPolicy(
        new iam.PolicyStatement({
            actions: ['cloudformation:DescribeStacks'],
            resources: [Fn.sub('arn:${AWS::Partition}:cloudformation:${AWS::Region}:${AWS::AccountId}:stack/gpubox/*')],
        }),
    );
    // eks-v2's AccessEntry has no Kubernetes groups: the L1, with no access policy (RBAC alone grants the rights)
    new eks.CfnAccessEntry(stack, 'TeamAccess', {
        clusterName: cluster.clusterName,
        principalArn: team.roleArn,
        kubernetesGroups: [TEAM_GROUP],
        type: 'STANDARD',
    });

    new CfnOutput(stack, 'ClusterName', { value: cluster.clusterName });
    new CfnOutput(stack, 'ClusterArn', { value: cluster.clusterArn });
    new CfnOutput(stack, 'EndpointHost', { value: Fn.select(1, Fn.split('//', cluster.clusterEndpoint)) });
    new CfnOutput(stack, 'SsmInstanceId', { value: host.instance.instanceId });
    new CfnOutput(stack, 'TeamRoleArn', { value: team.roleArn });
    return stack;
}
