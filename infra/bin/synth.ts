// make synth: writes the committed bootstrap template gpubox hands an admin, in src/gpubox/cfn/ (run from infra/). The
// cluster's is synthesized at gpubox cluster create, in the person's account (bin/synth-cluster.ts).
import { writeFileSync } from 'node:fs';
import * as bootstrap from '../lib/bootstrap.ts';

writeFileSync('../src/gpubox/cfn/bootstrap.yaml', bootstrap.render('cdk.out/bootstrap'));
