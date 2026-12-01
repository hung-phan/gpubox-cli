// gpubox's path to the EKS API's private endpoint: an SSM port-forward on 127.0.0.1 through this t3.nano, in ec2.Instance's
// default placement (the first private subnet: no public IP).
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import { Construct } from 'constructs';

export interface SsmHostProps {
    readonly vpc: ec2.IVpc;
    readonly securityGroup: ec2.ISecurityGroup;
}

export class SsmHost extends Construct {
    readonly instance: ec2.Instance;

    constructor(scope: Construct, id: string, props: SsmHostProps) {
        super(scope, id);
        this.instance = new ec2.Instance(this, 'Instance', {
            vpc: props.vpc,
            securityGroup: props.securityGroup,
            instanceType: new ec2.InstanceType('t3.nano'),
            machineImage: ec2.MachineImage.latestAmazonLinux2023(),
            ssmSessionPermissions: true, // its own role with AmazonSSMManagedInstanceCore
            httpTokens: ec2.HttpTokens.REQUIRED,
        });
        this.instance.node.addDependency(props.vpc.selectSubnets().internetConnectivityEstablished); // its agent reaches SSM via the NAT
    }
}
