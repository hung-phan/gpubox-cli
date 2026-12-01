// gpubox cluster create's synth (gpubox.targets.cluster.synth): argv[2] is JSON {account, region, context, outdir},
// argv[3] the file the template's YAML goes to.
import { writeFileSync } from 'node:fs';
import * as cluster from '../lib/cluster.ts';

const { account, region, context, outdir } = JSON.parse(process.argv[2]);
writeFileSync(process.argv[3], cluster.render(outdir, { account, region }, context));
