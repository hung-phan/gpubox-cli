import { join } from 'node:path';
import { template } from '../lib/bootstrap.ts';

const j = template(join(__dirname, '..', 'cdk.out', 'test-bootstrap'));
const res: Record<string, { Type: string; Properties: any }> = j.Resources;
const list = (x: any) => (Array.isArray(x) ? x : [x]);
// every statement, both Fn::If branches of a conditional one included (the false branch is AWS::NoValue)
const statements = (doc: any): any[] => doc.Statement.flatMap((s: any) => (s['Fn::If'] ? [s['Fn::If'][1]] : [s]));

test('the kept stacks update in place: the same logical IDs, parameters, conditions and outputs', () => {
    expect(Object.keys(res)).toEqual(['Bucket', 'TlsOnly', 'RuntimeRole', 'TrainRole', 'Role']);
    expect(Object.keys(j.Parameters)).toEqual([
        'DeployPrincipals',
        'AllowedInstanceTypes',
        'AllowedRegions',
        'BedrockModelArns',
        'TrainInstanceTypes',
        'TrainMaxRuntimeSeconds',
        'RequireNetworkIsolation',
    ]);
    expect(Object.keys(j.Conditions)).toEqual(['HasBedrock', 'RequireIsolation', 'FirstRegion']);
    expect(Object.keys(j.Outputs)).toEqual([
        'RoleArn',
        'RuntimeRoleArn',
        'TrainRoleArn',
        'BucketName',
        'BootstrapVersion',
    ]);
});

test('the bucket blocks all public access', () => {
    expect(res.Bucket.Properties.PublicAccessBlockConfiguration).toEqual({
        BlockPublicAcls: true,
        BlockPublicPolicy: true,
        IgnorePublicAcls: true,
        RestrictPublicBuckets: true,
    });
    expect(res.Bucket.Properties.OwnershipControls).toEqual({ Rules: [{ ObjectOwnership: 'BucketOwnerEnforced' }] });
    expect((res.Bucket as any).DeletionPolicy).toBe('Delete');
});

test('the bucket policy denies every request without TLS, to the bucket and its objects', () => {
    expect(res.TlsOnly.Properties.Bucket).toEqual({ Ref: 'Bucket' });
    expect(res.TlsOnly.Properties.PolicyDocument.Statement).toEqual([
        {
            Effect: 'Deny',
            Principal: { AWS: '*' },
            Action: 's3:*',
            Resource: [
                { 'Fn::GetAtt': ['Bucket', 'Arn'] },
                { 'Fn::Join': ['', [{ 'Fn::GetAtt': ['Bucket', 'Arn'] }, '/*']] },
            ],
            Condition: { Bool: { 'aws:SecureTransport': 'false' } },
        },
    ]);
});

test('no IAM policy allows every action on every resource', () => {
    const roles = Object.values(res).filter((r) => r.Type === 'AWS::IAM::Role');
    expect(roles).toHaveLength(3);
    for (const r of roles) {
        for (const p of r.Properties.Policies) {
            for (const s of statements(p.PolicyDocument)) {
                if (s.Effect !== 'Allow') continue;
                expect(list(s.Action).includes('*') && list(s.Resource).includes('*')).toBe(false);
            }
        }
    }
});

test("the roles' trust principals are unchanged", () => {
    const trust = (id: string) => res[id].Properties.AssumeRolePolicyDocument.Statement;
    for (const id of ['RuntimeRole', 'TrainRole']) {
        expect(trust(id).map((s: any) => [s.Effect, s.Principal, s.Action])).toEqual([
            ['Allow', { Service: 'sagemaker.amazonaws.com' }, 'sts:AssumeRole'],
        ]);
    }
    expect(trust('TrainRole')[0].Condition).toEqual({
        StringEquals: { 'aws:SourceAccount': { Ref: 'AWS::AccountId' } },
        ArnLike: {
            'aws:SourceArn': { 'Fn::Sub': 'arn:${AWS::Partition}:sagemaker:*:${AWS::AccountId}:training-job/gpubox-*' },
        },
    });
    expect(trust('Role').map((s: any) => [s.Effect, s.Principal, s.Action])).toEqual([
        ['Allow', { AWS: { Ref: 'DeployPrincipals' } }, ['sts:AssumeRole', 'sts:TagSession']],
    ]);
});

test('asset-free and bootstrap-free: no bootstrap rule, no CDK metadata, no Lambda', () => {
    expect(j.Rules).toBeUndefined();
    expect(j.Metadata).toBeUndefined();
    expect(Object.values(res).filter((r) => /Lambda|CDK::Metadata|CustomResource|Custom::/.test(r.Type))).toEqual([]);
    expect(JSON.stringify(j)).not.toContain('aws:cdk:');
});
