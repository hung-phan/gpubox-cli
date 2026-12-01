// GCS fault tolerance's store (human 2026-10-27/28: "GCS is necessary", "i use serverless elasticache"; the
// maintainer's production cache): every RayService keeps its GCS here, so a head restart loses no state. Valkey Serverless, TLS always
// on, in the private subnets, reachable on 6379 (the endpoint) and 6380 (its reader) only from the groups Ray pods sit
// in (tighter than the maintainer's production VPC CIDR). L1: aws-cdk-lib has no ElastiCache Serverless L2.
import { Fn } from 'aws-cdk-lib';
import * as ec2 from 'aws-cdk-lib/aws-ec2';
import * as elasticache from 'aws-cdk-lib/aws-elasticache';
import { Construct } from 'constructs';

export interface CacheProps {
    readonly vpc: ec2.IVpc;
    readonly from: ec2.IPeer[];
}

export class Cache extends Construct {
    readonly cache: elasticache.CfnServerlessCache;
    readonly securityGroup: ec2.SecurityGroup;

    constructor(scope: Construct, id: string, props: CacheProps) {
        super(scope, id);
        this.securityGroup = new ec2.SecurityGroup(this, 'Sg', {
            vpc: props.vpc,
            securityGroupName: Fn.sub('gpubox-${Id}-cache'),
            description: 'gpubox GCS cache, 6379-6380 only from the cluster groups',
        });
        for (const peer of props.from) this.securityGroup.addIngressRule(peer, ec2.Port.tcpRange(6379, 6380));
        // Both floors and caps, as the maintainer's production cache does (human 2026-10-28): the floor is reserved and billed even
        // idle (1 GB + 1,000 ECPU/s, about $0.092/h), so a head restart never waits on a scale-up; the caps are AWS's own
        this.cache = new elasticache.CfnServerlessCache(this, 'Resource', {
            serverlessCacheName: Fn.sub('gpubox-${Id}'),
            engine: 'valkey',
            subnetIds: props.vpc.privateSubnets.map((n) => n.subnetId),
            securityGroupIds: [this.securityGroup.securityGroupId],
            cacheUsageLimits: {
                dataStorage: { minimum: 1, maximum: 5000, unit: 'GB' },
                ecpuPerSecond: { minimum: 1_000, maximum: 15_000_000 },
            },
        });
    }
}
