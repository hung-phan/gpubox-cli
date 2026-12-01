// What a --hyperpod group needs from the stack (and every stack makes, so a resume can add groups): the HyperPod nodes'
// role and the lifecycle-script bucket HyperPod reads its OnCreate script from (it takes s3://sagemaker-* only).
import { Fn } from 'aws-cdk-lib';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as s3 from 'aws-cdk-lib/aws-s3';
import { Construct } from 'constructs';
import { privateBucket } from './bucket.ts';

export class HyperPodParts extends Construct {
    readonly nodeRole: iam.Role;
    readonly bucket: s3.Bucket;

    constructor(scope: Construct, id: string) {
        super(scope, id);
        this.bucket = privateBucket(this, 'LifecycleBucket', { bucketName: Fn.sub('sagemaker-gpubox-${Id}') });
        this.nodeRole = new iam.Role(this, 'NodeRole', {
            roleName: Fn.sub('gpubox-${Id}-node'),
            assumedBy: new iam.ServicePrincipal('sagemaker.amazonaws.com'),
            managedPolicies: [iam.ManagedPolicy.fromAwsManagedPolicyName('AmazonSageMakerClusterInstanceRolePolicy')],
            inlinePolicies: {
                // Verbatim from "IAM role for SageMaker HyperPod > Using Amazon EKS",
                // https://docs.aws.amazon.com/sagemaker/latest/dg/sagemaker-hyperpod-prerequisites-iam.html (read 2026-10-25)
                'hyperpod-eks': new iam.PolicyDocument({
                    statements: [
                        new iam.PolicyStatement({
                            actions: [
                                'ec2:AssignPrivateIpAddresses',
                                'ec2:AttachNetworkInterface',
                                'ec2:CreateNetworkInterface',
                                'ec2:CreateNetworkInterfacePermission',
                                'ec2:DeleteNetworkInterface',
                                'ec2:DeleteNetworkInterfacePermission',
                                'ec2:DescribeInstances',
                                'ec2:DescribeInstanceTypes',
                                'ec2:DescribeNetworkInterfaces',
                                'ec2:DescribeTags',
                                'ec2:DescribeVpcs',
                                'ec2:DescribeDhcpOptions',
                                'ec2:DescribeSubnets',
                                'ec2:DescribeSecurityGroups',
                                'ec2:DetachNetworkInterface',
                                'ec2:ModifyNetworkInterfaceAttribute',
                                'ec2:UnassignPrivateIpAddresses',
                                'ecr:BatchCheckLayerAvailability',
                                'ecr:BatchGetImage',
                                'ecr:GetAuthorizationToken',
                                'ecr:GetDownloadUrlForLayer',
                                'eks-auth:AssumeRoleForPodIdentity',
                            ],
                            resources: ['*'],
                        }),
                        new iam.PolicyStatement({
                            actions: ['ec2:CreateTags'],
                            resources: ['arn:aws:ec2:*:*:network-interface/*'],
                        }),
                    ],
                }),
                // the frame's own lifecycle bucket only
                'lifecycle-script': new iam.PolicyDocument({
                    statements: [
                        new iam.PolicyStatement({
                            actions: ['s3:GetObject'],
                            resources: [this.bucket.arnForObjects('*')],
                        }),
                        new iam.PolicyStatement({ actions: ['s3:ListBucket'], resources: [this.bucket.bucketArn] }),
                    ],
                }),
            },
        });
    }
}
