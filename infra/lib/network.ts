// The cluster's network: CDK's own ec2.Vpc blueprint (human 2026-10-28: "the default value from the high-level
// construct is good blueprint"): 10.0.0.0/16 in the region's first three AZs (maxAzs' default; gpubox's synth passes
// the zones it may use as the stack's availability-zones context), a public and a private subnet per AZ, a NAT
// gateway per AZ in its public subnet, each private subnet out through its own AZ's NAT. With --vpc (the gpubox:vpc
// context) the person's own VPC and private subnets instead: nothing of the network is made.
import { Stack } from 'aws-cdk-lib';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import { Construct } from 'constructs';

export interface NetworkProps {
    readonly vpc?: { readonly id: string; readonly subnets: string[] }; // --vpc: one subnet per context zone, in order
}

export class Network extends Construct {
    readonly vpc: ec2.IVpc;

    constructor(scope: Construct, id: string, props: NetworkProps) {
        super(scope, id);
        this.vpc = props.vpc
            ? ec2.Vpc.fromVpcAttributes(this, 'Vpc', {
                  vpcId: props.vpc.id,
                  availabilityZones: Stack.of(this).availabilityZones,
                  privateSubnetIds: props.vpc.subnets,
              })
            : new ec2.Vpc(this, 'Vpc', {
                  // free, and ECR's image layers come from S3 through it instead of the NAT's per-GB charge (human 2026-10-28)
                  gatewayEndpoints: { S3Gateway: { service: ec2.GatewayVpcEndpointAwsService.S3 } },
              });
    }
}
