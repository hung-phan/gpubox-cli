// A Pod Identity role and its association, as the maintainer's production Pod Identity construct, but the
// role's trust is held to this cluster and service account (and namespace, when given) by the session tags EKS sets.
import * as eks from 'aws-cdk-lib/aws-eks-v2';
import * as iam from 'aws-cdk-lib/aws-iam';
import { Construct } from 'constructs';

export interface PodRoleProps {
    readonly cluster: eks.ICluster;
    readonly namespace?: string;
    readonly serviceAccount: string;
    readonly roleName: string;
    readonly managedPolicies: iam.IManagedPolicy[];
}

/** A role only pods of `serviceAccount` (in `namespace`, when given) on `cluster` can assume through Pod Identity. */
export function podRole(scope: Construct, id: string, props: PodRoleProps): iam.Role {
    const tags = {
        'aws:RequestTag/eks-cluster-arn': props.cluster.clusterArn,
        ...(props.namespace && { 'aws:RequestTag/kubernetes-namespace': props.namespace }),
        'aws:RequestTag/kubernetes-service-account': props.serviceAccount,
    };
    return new iam.Role(scope, id, {
        roleName: props.roleName,
        assumedBy: new iam.ServicePrincipal('pods.eks.amazonaws.com')
            .withConditions({ StringEquals: tags })
            .withSessionTags(),
        managedPolicies: props.managedPolicies,
    });
}

/** podRole and its Pod Identity association, so the role is bound before anything runs as the service account. */
export class PodIdentity extends Construct {
    readonly role: iam.Role;
    readonly association: eks.CfnPodIdentityAssociation;

    constructor(scope: Construct, id: string, props: PodRoleProps & { readonly namespace: string }) {
        super(scope, id);
        this.role = podRole(this, 'Role', props);
        this.association = new eks.CfnPodIdentityAssociation(this, 'Association', {
            clusterName: props.cluster.clusterName,
            namespace: props.namespace,
            serviceAccount: props.serviceAccount,
            roleArn: this.role.roleArn,
        });
    }
}
