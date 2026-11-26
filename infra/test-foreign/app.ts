// The foreign EKS cluster's CDK app (foreign.ts), synthesized by tests/harness/foreign_eks.py, which creates the stack:
// the run and the admin role's ARN come as context (-c run=... -c admin=...), never from the repo.
import { App } from 'aws-cdk-lib';
import { foreignStack } from './foreign.ts';

const app = new App({ analyticsReporting: false });
foreignStack(app, { run: app.node.getContext('run'), admin: app.node.getContext('admin') });
