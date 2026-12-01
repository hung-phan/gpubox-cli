// What a multi-node EFA deployment needs from the stack: the role its managed node group's nodes run with, and the
// cluster access entry that lets their kubelet register (human 2026-11-18: Auto Mode by default, a node group for the
// EFA case). Every stack makes both, so a deployment above one node needs no cluster change; they cost nothing while
// no node group exists. gpubox makes the node group itself at deploy time, sized for that one deployment
// (gpubox.targets.eks.efa_pool), and deletes it with the deployment.
//
// No security group here: the nodes' EFA interfaces go in FrameSg, which already allows all traffic from itself and
// all traffic out -- exactly what EFA asks for.
import { Fn } from 'aws-cdk-lib';
import * as eks from 'aws-cdk-lib/aws-eks-v2';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Construct } from 'constructs';

export interface EfaNodesProps {
    readonly cluster: eks.ICluster;
}

export class EfaNodes extends Construct {
    readonly nodeRole: iam.Role;

    constructor(scope: Construct, id: string, props: EfaNodesProps) {
        super(scope, id);
        this.nodeRole = new iam.Role(this, 'NodeRole', {
            roleName: Fn.sub('gpubox-${Id}-efa-node'),
            assumedBy: new iam.ServicePrincipal('ec2.amazonaws.com'),
            managedPolicies: [
                // the three an AL2023 managed node group needs, measured on the 2026-11-18 p4d run: the kubelet's own
                // calls, the VPC CNI's address management, and pulling images -- pull-only, as Auto Mode's own node
                // role does in this same cluster (nothing on a node reads an image's metadata)
                iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonEKSWorkerNodePolicy'),
                iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonEKS_CNI_Policy'),
                iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonEC2ContainerRegistryPullOnly'),
            ],
        });
        // EC2_LINUX: the node's own username and groups, and no access policy (EKS refuses one on this type)
        new eks.AccessEntry(this, 'NodeAccess', {
            cluster: props.cluster,
            principal: this.nodeRole.roleArn,
            accessEntryType: eks.AccessEntryType.EC2_LINUX,
            accessPolicies: [],
        });
    }
}
