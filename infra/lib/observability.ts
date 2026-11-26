// What the cluster reports to: the CloudWatch add-on's log groups and its agent's Pod Identity (every cluster), and
// with --hyperpod the observability add-on's Prometheus workspace and collector role.
import { CfnCondition, Fn, RemovalPolicy } from 'aws-cdk-lib';
import * as aps from 'aws-cdk-lib/aws-aps';
import * as eks from 'aws-cdk-lib/aws-eks-v2';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as logs from 'aws-cdk-lib/aws-logs';
import { Construct } from 'constructs';
import { PodIdentity, podRole } from './pod-identity.ts';

export interface ObservabilityProps {
    readonly cluster: eks.Cluster;
    readonly hyperpod: CfnCondition; // the HyperPod parts only with --hyperpod
    readonly logRetentionDays: number; // gpubox cluster create --log-retention-days: all four groups
}

export class Observability extends Construct {
    readonly amp: aps.CfnWorkspace;
    readonly collectorRole: iam.Role;

    constructor(scope: Construct, id: string, props: ObservabilityProps) {
        super(scope, id);
        // The CloudWatch add-on's groups, owned so delete takes them; the cluster depends on them, so they go after it and
        // its nodes, and Fluent Bit can't make them again. Host: Fluent Bit's host-log.conf writes there too.
        for (const kind of ['application', 'dataplane', 'performance', 'host']) {
            const group = new logs.LogGroup(this, kind, {
                logGroupName: Fn.sub(`/aws/containerinsights/gpubox-\${Id}/${kind}`),
                retention: props.logRetentionDays as logs.RetentionDays, // a CloudWatch value: gpubox's spec checks it
                removalPolicy: RemovalPolicy.DESTROY,
            });
            props.cluster.node.addDependency(group);
        }
        // the CloudWatch agent's role and association, made before gpubox creates the add-on
        new PodIdentity(this, 'CloudWatch', {
            cluster: props.cluster,
            namespace: 'amazon-cloudwatch',
            serviceAccount: 'cloudwatch-agent',
            roleName: Fn.sub('gpubox-${Id}-cw'),
            managedPolicies: [iam.ManagedPolicy.fromAwsManagedPolicyName('CloudWatchAgentServerPolicy')],
        });
        // L1: aws-cdk-lib has no stable Prometheus L2. No Grafana: its workspace URL is internet-reachable
        this.amp = new aps.CfnWorkspace(this, 'Amp', { alias: Fn.sub('gpubox-${Id}') });
        this.amp.cfnOptions.condition = props.hyperpod;
        // the add-on makes its own association (spec's podIdentityAssociations), so the role alone
        this.collectorRole = podRole(this, 'Collector', {
            cluster: props.cluster,
            serviceAccount: 'hyperpod-observability-operator-otel-collector',
            roleName: Fn.sub('gpubox-${Id}-obs'),
            managedPolicies: [
                iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonPrometheusRemoteWriteAccess'),
                iam.ManagedPolicy.fromAwsManagedPolicyName('CloudWatchAgentServerPolicy'),
            ],
        });
        (this.collectorRole.node.defaultChild as iam.CfnRole).cfnOptions.condition = props.hyperpod;
    }
}
