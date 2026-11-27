import { join } from 'node:path';
import { Template } from 'aws-cdk-lib/assertions';
import { RETENTION_CONTEXT, template, VPC_CONTEXT } from '../lib/cluster.ts';

// placeholders only: gpubox synthesizes with the person's own account and the zones its preflight passed
const ENV = { account: '123456789012', region: 'us-east-1' };
const AZS = {
    'availability-zones:account=123456789012:region=us-east-1': [
        'us-east-1a',
        'us-east-1b',
        'us-east-1c',
        'us-east-1d',
    ],
};
const OUT = join(__dirname, '..', 'cdk.out', 'test');
const t = Template.fromJSON(template(OUT, ENV, AZS));
type Res = { Type: string; Properties?: any; DependsOn?: string[] };
const res: Record<string, Res> = t.toJSON().Resources;
const ref = (x: any): string => x?.Ref;
const of = (type: string) => Object.entries(res).filter(([, r]) => r.Type === type);
const routes = of('AWS::EC2::Route').map(([, r]) => r.Properties);
const assocs = of('AWS::EC2::SubnetRouteTableAssociation').map(([, a]) => a.Properties);
const igwTables = new Set(routes.filter((r) => r.GatewayId).map((r) => ref(r.RouteTableId)));
// the public subnets: those whose route table goes to the internet gateway
const publicSubnets = new Set(assocs.filter((a) => igwTables.has(ref(a.RouteTableId))).map((a) => ref(a.SubnetId)));
const [[eksId, eks]] = of('AWS::EKS::Cluster');
const privateSubnets = of('AWS::EC2::Subnet')
    .map(([k]) => k)
    .filter((k) => !publicSubnets.has(k))
    .sort();

test("ec2.Vpc's default three AZs, the first three of the context's zones: a public and a private subnet in each", () => {
    const zones = (ids: string[]) => ids.map((k) => res[k].Properties.AvailabilityZone).sort();
    expect(zones([...publicSubnets])).toEqual(['us-east-1a', 'us-east-1b', 'us-east-1c']);
    expect(zones(privateSubnets)).toEqual(['us-east-1a', 'us-east-1b', 'us-east-1c']);
    expect(of('AWS::EC2::NatGateway')).toHaveLength(3);
});

test('the public subnets hold the NAT gateways alone; nothing else of the stack names them', () => {
    expect(publicSubnets.size).toBe(3);
    const natSubnets = of('AWS::EC2::NatGateway').map(([, n]) => ref(n.Properties.SubnetId));
    expect(natSubnets.sort()).toEqual([...publicSubnets].sort());
    for (const [id, r] of Object.entries(res)) {
        if (['AWS::EC2::NatGateway', 'AWS::EC2::SubnetRouteTableAssociation'].includes(r.Type)) continue;
        const text = JSON.stringify(r.Properties ?? {});
        for (const s of publicSubnets) expect(text.includes(`"${s}"`) ? `${id} names ${s}` : '').toBe('');
    }
});

test('the private subnets assign no public IP on launch', () => {
    for (const [id, s] of of('AWS::EC2::Subnet'))
        if (!publicSubnets.has(id)) expect(s.Properties.MapPublicIpOnLaunch).toBe(false);
});

test("each private subnet's default route is its own AZ's NAT, never an internet gateway", () => {
    const priv = assocs.filter((a) => !igwTables.has(ref(a.RouteTableId)));
    expect(priv.map((a) => ref(a.SubnetId)).sort()).toEqual(privateSubnets);
    for (const a of priv) {
        const own = routes.filter((r) => ref(r.RouteTableId) === ref(a.RouteTableId));
        expect(own).toHaveLength(1);
        expect(own[0].DestinationCidrBlock).toBe('0.0.0.0/0');
        expect(own[0].GatewayId).toBeUndefined();
        const natSubnet = ref(res[ref(own[0].NatGatewayId)].Properties.SubnetId);
        expect(res[natSubnet].Properties.AvailabilityZone).toEqual(res[ref(a.SubnetId)].Properties.AvailabilityZone);
    }
});

test('the EKS cluster, the SSM host and the cache use the private subnets only', () => {
    expect(eks.Properties.ResourcesVpcConfig.SubnetIds.map(ref).sort()).toEqual(privateSubnets);
    const [[, ssm]] = of('AWS::EC2::Instance');
    expect(privateSubnets).toContain(ref(ssm.Properties.SubnetId));
    expect(ssm.Properties.AvailabilityZone).toBe(res[ref(ssm.Properties.SubnetId)].Properties.AvailabilityZone);
    expect(ssm.Properties.MetadataOptions).toEqual({ HttpTokens: 'required' });
    const [[, cache]] = of('AWS::ElastiCache::ServerlessCache');
    expect(cache.Properties.SubnetIds.map(ref).sort()).toEqual(privateSubnets);
    const joined = t.toJSON().Outputs.PrivateSubnets.Value['Fn::Join'];
    expect([joined[0], joined[1].map(ref).sort()]).toEqual([',', privateSubnets]);
});

test("the EKS API is public and private (eks-v2's default), Auto Mode with both built-in pools", () => {
    expect(eks.Properties.ResourcesVpcConfig).toMatchObject({
        EndpointPublicAccess: true,
        EndpointPrivateAccess: true,
    });
    expect([...eks.Properties.ComputeConfig.NodePools].sort()).toEqual(['general-purpose', 'system']);
});

test('the S3 gateway endpoint is there, on the private route tables, with no policy', () => {
    const eps = of('AWS::EC2::VPCEndpoint');
    expect(eps).toHaveLength(1);
    const [[, gw]] = eps;
    expect(gw.Properties.VpcEndpointType).toBe('Gateway');
    expect(gw.Properties.PolicyDocument).toBeUndefined();
    const privateTables = assocs
        .filter((a) => privateSubnets.includes(ref(a.SubnetId)))
        .map((a) => ref(a.RouteTableId));
    expect(gw.Properties.RouteTableIds.map(ref)).toEqual(expect.arrayContaining(privateTables));
});

test("security-group ingress only from the stack's own groups or EKS's, never an address range", () => {
    const rules = [
        ...of('AWS::EC2::SecurityGroupIngress').map(([, r]) => r.Properties),
        ...of('AWS::EC2::SecurityGroup').flatMap(([, g]) => g.Properties.SecurityGroupIngress ?? []),
    ];
    expect(rules.length).toBeGreaterThan(0);
    const groups = new Set(of('AWS::EC2::SecurityGroup').map(([k]) => k));
    for (const r of rules) {
        expect([r.CidrIp, r.CidrIpv6, r.SourcePrefixListId]).toEqual([undefined, undefined, undefined]);
        const [src, attr] = r.SourceSecurityGroupId['Fn::GetAtt'];
        if (groups.has(src)) expect(attr).toBe('GroupId');
        else expect([src, attr]).toEqual([eksId, 'ClusterSecurityGroupId']);
    }
});

test("the GCS cache is valkey, reachable on 6379-6380 from the cluster's groups alone", () => {
    const [[, cache]] = of('AWS::ElastiCache::ServerlessCache');
    expect(cache.Properties.Engine).toBe('valkey');
    const sg = cache.Properties.SecurityGroupIds[0]['Fn::GetAtt'][0];
    const rules = [
        ...(res[sg].Properties.SecurityGroupIngress ?? []),
        ...of('AWS::EC2::SecurityGroupIngress')
            .map(([, r]) => r.Properties)
            .filter((r) => r.GroupId['Fn::GetAtt']?.[0] === sg),
    ];
    expect(rules.map((r) => [r.IpProtocol, r.FromPort, r.ToPort])).toEqual([
        ['tcp', 6379, 6380],
        ['tcp', 6379, 6380],
    ]);
    const frameSg = eks.Properties.ResourcesVpcConfig.SecurityGroupIds[0]['Fn::GetAtt'][0];
    expect(rules.map((r) => r.SourceSecurityGroupId['Fn::GetAtt'].join('.')).sort()).toEqual(
        [`${eksId}.ClusterSecurityGroupId`, `${frameSg}.GroupId`].sort(),
    );
});

test('FrameSg allows all traffic from and to itself, which is what EFA needs in both directions', () => {
    // Measured 2026-11-18: the default allow-all-outbound rule is a CIDR rule, and EFA's RDMA traffic carries no IP
    // header, so it is not matched by one. A node's efa-only cards, which are in this group, then failed the NCCL
    // handshake (libfabric prov_errno 4126) while card 0, which is also in the cluster group, carried its channels.
    const frame = of('AWS::EC2::SecurityGroup').find(([, r]) =>
        JSON.stringify(r.Properties.GroupDescription ?? '').includes('HyperPod cluster'),
    )!;
    // a self-reference cannot be an inline rule, so CDK renders each as its own resource
    const self = (kind: string, peer: string) =>
        of(kind).filter(
            ([, r]) =>
                r.Properties.IpProtocol === '-1' &&
                r.Properties.GroupId?.['Fn::GetAtt']?.[0] === frame[0] &&
                r.Properties[peer]?.['Fn::GetAtt']?.[0] === frame[0],
        );
    expect(self('AWS::EC2::SecurityGroupIngress', 'SourceSecurityGroupId')).toHaveLength(1);
    expect(self('AWS::EC2::SecurityGroupEgress', 'DestinationSecurityGroupId')).toHaveLength(1);
});

test("the EFA node group's role is an EC2 node role with an EC2_LINUX access entry and no policy of its own", () => {
    // gpubox makes the node group itself at deploy time (efa_pool); the stack holds only what a cluster needs once
    const [[roleId, role]] = of('AWS::IAM::Role').filter(([, r]) =>
        (r.Properties.ManagedPolicyArns ?? []).some((a: any) => JSON.stringify(a).includes('AmazonEKS_CNI_Policy')),
    );
    expect(role.Properties.AssumeRolePolicyDocument.Statement[0].Principal.Service).toBe('ec2.amazonaws.com');
    const named = (a: any) => /policy\/([\w-]+)/.exec(JSON.stringify(a))?.[1];
    expect(role.Properties.ManagedPolicyArns.map(named).sort()).toEqual([
        'AmazonEC2ContainerRegistryPullOnly',
        'AmazonEKSWorkerNodePolicy',
        'AmazonEKS_CNI_Policy',
    ]);
    expect(role.Properties.Policies).toBeUndefined(); // the three managed ones alone
    const [[, entry]] = of('AWS::EKS::AccessEntry');
    expect(entry.Properties.Type).toBe('EC2_LINUX');
    expect(entry.Properties.AccessPolicies).toEqual([]); // EKS refuses one on this type
    expect(entry.Properties.PrincipalArn['Fn::GetAtt']).toEqual([roleId, 'Arn']);
    expect(ref(entry.Properties.ClusterName)).toBe(eksId);
});

test('asset-free and bootstrap-free: no bootstrap parameter or rule, no CDK metadata, no Lambda or kubectl', () => {
    const j = t.toJSON();
    expect(j.Rules).toBeUndefined();
    // the SSM host's AMI is a parameter with its own default (ec2.MachineImage.latestAmazonLinux2023)
    const ami = Object.entries(j.Parameters).filter(([, p]: any) => p.Type.startsWith('AWS::SSM::Parameter::Value'));
    expect(ami.map(([, p]: any) => p.Default)).toEqual([
        '/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-6.1-x86_64',
    ]);
    expect(
        Object.keys(j.Parameters)
            .filter((k) => k !== ami[0][0])
            .sort(),
    ).toEqual(['Bucket', 'Id', 'Observability']);
    expect(Object.values(res).filter((r) => /Lambda|CDK::Metadata|CustomResource|Custom::/.test(r.Type))).toEqual([]);
    // eks-v2's KubectlReadyBarrier SSM parameter stays (its default; it bills nothing): the rest of the template only
    const rest = JSON.stringify({
        ...j,
        Resources: Object.fromEntries(Object.entries(res).filter(([k]) => !k.includes('KubectlReadyBarrier'))),
    });
    expect(rest).not.toMatch(/AssetParameters|cdk-bootstrap|BootstrapVersion|kubectl/i);
    expect(rest).not.toContain('aws:cdk:');
});

test("with --vpc: the person's VPC and private subnets, none of gpubox's network", () => {
    const vpc = { id: 'vpc-0123456789abcdef0', subnets: ['subnet-0aaaaaaaaaaaaaaa1', 'subnet-0bbbbbbbbbbbbbbb1'] };
    const zones = { 'availability-zones:account=123456789012:region=us-east-1': ['us-east-1a', 'us-east-1b'] };
    const j = template(join(OUT, '..', 'test-vpc'), ENV, { ...zones, [VPC_CONTEXT]: vpc });
    const types = Object.values(j.Resources).map((r: any) => r.Type);
    expect(types.filter((x) => /EC2::(VPC|Subnet|InternetGateway|NatGateway|EIP|Route|VPCEndpoint)/.test(x))).toEqual(
        [],
    );
    const [eksR] = Object.values(j.Resources).filter((r: any) => r.Type === 'AWS::EKS::Cluster') as any[];
    expect(eksR.Properties.ResourcesVpcConfig.SubnetIds).toEqual(vpc.subnets);
    expect(j.Outputs.PrivateSubnets.Value).toBe(vpc.subnets.join(','));
    expect(j.Outputs.VpcId.Value).toBe(vpc.id);
});

test("a missing availability-zones context fails the synth instead of using CDK's dummy zones", () => {
    expect(() => template(join(OUT, '..', 'test-none'), ENV, {})).toThrow(/availability-zones:account=123456789012/);
});

test("every security group rule's description uses only the characters EC2 accepts", () => {
    // EC2 refused "EKS's cluster group" at create time (test-stack 2026-10-28): an apostrophe is not in its set
    for (const [id, r] of Object.entries(res)) {
        const rules = [
            r.Properties,
            ...(r.Properties?.SecurityGroupIngress ?? []),
            ...(r.Properties?.SecurityGroupEgress ?? []),
        ];
        for (const d of rules.map((x) => x?.Description).filter((x) => typeof x === 'string'))
            expect(/^[a-zA-Z0-9. _\-:/()#,@[\]+=&;{}!$*]{0,255}$/.test(d) ? '' : `${id}: ${d}`).toBe('');
    }
});

test('the four Container Insights groups keep 30 days, or --log-retention-days (the context) for all four', () => {
    const days = (r: Record<string, Res>) =>
        Object.values(r)
            .filter((x) => x.Type === 'AWS::Logs::LogGroup')
            .map((x) => x.Properties.RetentionInDays);
    expect(days(res)).toEqual([30, 30, 30, 30]);
    const week = template(join(OUT, '..', 'test-retention'), ENV, { ...AZS, [RETENTION_CONTEXT]: 7 }).Resources;
    expect(days(week)).toEqual([7, 7, 7, 7]);
});
