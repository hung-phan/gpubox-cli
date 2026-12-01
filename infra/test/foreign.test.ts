import { join } from 'node:path';
import { App } from 'aws-cdk-lib';
import { Template } from 'aws-cdk-lib/assertions';
import { foreignStack, TEAM_GROUP } from '../test-foreign/foreign.ts';

// placeholders only: the harness passes the run and the admin role's ARN as context
const app = new App({ outdir: join(__dirname, '..', 'cdk.out', 'foreign') });
const t = Template.fromStack(foreignStack(app, { run: '0a1b2c3d', admin: 'arn:aws:iam::123456789012:role/admin' }));
const res: Record<string, { Type: string; Properties?: any }> = t.toJSON().Resources;
const of = (type: string) => Object.values(res).filter((r) => r.Type === type);
const tagsOf = (r: any): Record<string, string> =>
    Object.fromEntries((r.Properties?.Tags ?? []).map((x: any) => [x.Key, x.Value]));

test('a private Auto Mode API: no public endpoint', () => {
    const [eks] = of('AWS::EKS::Cluster');
    expect(eks.Properties.Name).toBe('foreign-eks-0a1b2c3d');
    expect(eks.Properties.ResourcesVpcConfig.EndpointPublicAccess).toBe(false);
    expect(eks.Properties.ResourcesVpcConfig.EndpointPrivateAccess).toBe(true);
    expect(eks.Properties.ComputeConfig.Enabled).toBe(true);
});

test("nothing gpubox's made-by-gpubox check matches: no gpubox:* tag, no gpubox- name; the harness's tags on all", () => {
    for (const r of Object.values(res)) {
        expect(Object.keys(tagsOf(r)).filter((k) => k.startsWith('gpubox:'))).toEqual([]);
    }
    expect(tagsOf(of('AWS::EKS::Cluster')[0])).toMatchObject({ 'test:harness': 'foreign-eks', 'test:run': '0a1b2c3d' });
    expect(JSON.stringify(res)).not.toMatch(/"gpubox-[a-z0-9]/);
});

test('one NAT; the SSM host has no public IP; ingress only from the API group itself', () => {
    expect(of('AWS::EC2::NatGateway')).toHaveLength(1);
    expect(JSON.stringify(res)).not.toContain('kubernetes.io/role/elb');
    expect(of('AWS::EC2::Instance')[0].Properties.NetworkInterfaces).toBeUndefined();
    for (const g of of('AWS::EC2::SecurityGroupIngress')) expect(g.Properties.CidrIp).toBeUndefined();
    for (const g of of('AWS::EC2::SecurityGroup')) expect(g.Properties.SecurityGroupIngress ?? []).toEqual([]);
});

test('the team role maps to one Kubernetes group, with no access policy', () => {
    const [entry] = of('AWS::EKS::AccessEntry').filter((e) => e.Properties.KubernetesGroups);
    expect(entry.Properties.KubernetesGroups).toEqual([TEAM_GROUP]);
    expect(entry.Properties.AccessPolicies).toBeUndefined();
});
