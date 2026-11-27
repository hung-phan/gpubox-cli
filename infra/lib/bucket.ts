// A private S3 bucket: the L2's defaults (SSE-S3 encryption) plus what gpubox's nothing-public rule needs.
import { RemovalPolicy } from 'aws-cdk-lib';
import * as s3 from 'aws-cdk-lib/aws-s3';
import { Construct } from 'constructs';

/** Every public access blocked, TLS only, ACLs off, deleted with its stack. Not autoDeleteObjects (a Lambda):
 * gpubox's delete empties its buckets itself. SSE-S3, not KMS: nothing gpubox stores needs a customer key, and KMS
 * would add per-request charges and kms: grants to every role that reads it. */
export function privateBucket(scope: Construct, id: string, props: s3.BucketProps): s3.Bucket {
    return new s3.Bucket(scope, id, {
        blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
        enforceSSL: true,
        objectOwnership: s3.ObjectOwnership.BUCKET_OWNER_ENFORCED,
        removalPolicy: RemovalPolicy.DESTROY,
        ...props,
    });
}
