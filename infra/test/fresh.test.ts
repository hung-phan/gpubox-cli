import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as bootstrap from '../lib/bootstrap.ts';

const OUT = join(__dirname, '..', 'cdk.out', 'fresh');
const CFN = join(__dirname, '..', '..', 'src', 'gpubox', 'cfn');

// The committed bootstrap template is the snapshot: gpubox hands out that file, so it must be what infra/ synthesizes
test('bootstrap.yaml is the synthesized template (run make synth)', () => {
    expect(readFileSync(join(CFN, 'bootstrap.yaml'), 'utf8')).toBe(bootstrap.render(OUT));
});
