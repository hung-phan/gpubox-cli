// The EKS Auto Mode cluster at eks-v2's defaults (as the maintainer's production cluster): its own roles, API auth,
// creator admin, Auto Mode, the API endpoint public and private (nodes reach it privately), in the private subnets;
// gpubox adds FrameSg and no self-managed add-ons.
// No kubectl provider, manifests or Helm charts: gpubox applies those from Python after the stack, so the template
// holds no Lambda or asset.
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as eks from 'aws-cdk-lib/aws-eks-v2';
import { Fn } from 'aws-cdk-lib';
import { Construct } from 'constructs';

export interface ClusterProps {
    readonly vpc: ec2.IVpc;
}

export class Cluster extends Construct {
    readonly cluster: eks.Cluster;
    /** The EKS cluster's, the HyperPod nodes' and the SSM host's group: ingress only from itself */
    readonly frameSg: ec2.SecurityGroup;

    constructor(scope: Construct, id: string, props: ClusterProps) {
        super(scope, id);
        this.frameSg = new ec2.SecurityGroup(this, 'FrameSg', {
            vpc: props.vpc,
            securityGroupName: Fn.sub('gpubox-${Id}'),
            description: 'gpubox HyperPod cluster, ingress only from itself',
        });
        this.frameSg.addIngressRule(this.frameSg, ec2.Port.allTraffic(), 'itself');
        // Both directions have to name the group itself: EFA's RDMA traffic carries no IP header, so an allow-all rule
        // to 0.0.0.0/0 does not match it. EKS says the same on its own cluster security group ("Allows EFA traffic,
        // which is not matched by CIDR rules"). Measured 2026-11-18: without this rule a node's efa-only cards, which
        // are in this group, failed the NCCL handshake with libfabric prov_errno 4126 "Unresponsive receiver
        // (reachable by EFA device but handshake failed)" while card 0, also in the cluster group, carried its
        // channels fine. The rule is the L1 resource because addEgressRule drops it as redundant against the group's
        // own allow-all-outbound, which is that same wrong assumption, and refuses to render it any other way.
        new ec2.CfnSecurityGroupEgress(this, 'FrameSgEfa', {
            groupId: this.frameSg.securityGroupId,
            destinationSecurityGroupId: this.frameSg.securityGroupId,
            ipProtocol: '-1',
            description: 'itself: EFA is not matched by CIDR rules',
        });
        // Auto Mode as eks-v2 and EKS default it (human 2026-10-28: "remember to not touch or config it. Only add new pool
        // on top"): both built-in pools, eks-v2's own cluster and node roles; gpubox's pools go on top from Python. No secrets key:
        // EKS already envelope-encrypts Kubernetes API data with an AWS-owned key, and a KMS key would bill $1/month and
        // sit pending deletion for 7+ days after every delete.
        this.cluster = new eks.Cluster(this, 'Eks', {
            clusterName: Fn.sub('gpubox-${Id}'),
            version: eks.KubernetesVersion.of('1.37'),
            vpc: props.vpc,
            vpcSubnets: [{ subnetType: ec2.SubnetType.PRIVATE_WITH_EGRESS }],
            securityGroup: this.frameSg,
            endpointAccess: eks.EndpointAccess.PUBLIC_AND_PRIVATE, // eks-v2's default, explicit as in the maintainer's production cluster
            // gpubox creates the managed vpc-cni, kube-proxy and coredns for HyperPod; EKS's self-managed ones would conflict
            bootstrapSelfManagedAddons: false,
        });
    }
}
