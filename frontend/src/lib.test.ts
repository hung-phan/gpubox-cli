import { expect, test } from 'vitest';
import { type Row, type Status, commandsFor, costLine, rateNow, stateText, tone, waiting, waitingLine } from './lib';

const PRICE = { usd: 0.204, source: 'static us-east-1 rate', as_of: '2026-10-11' };
const live = (more: Partial<Status>): Status =>
    ({
        state: 'serving',
        target: 'sagemaker',
        billing: 'instances',
        instance_type: 'ml.c6i.xlarge',
        price_per_hour: PRICE,
        instances: { current: 1, desired: 1 },
        ...more,
    }) as Status;
const row = (id: string, waits: Row['awaiting_approval'] = []): Row => ({
    id,
    target: 'sagemaker',
    playground: true,
    logs: true,
    commands: ['gpubox status -d a-0a1b2c', 'gpubox down -d a-0a1b2c'],
    model: 'org/m',
    app: 'a',
    state: 'initialized',
    region: 'us-east-1',
    instance_type: 'ml.c6i.xlarge',
    price_per_hour: PRICE,
    awaiting_approval: waits,
});

test('rateNow is what the running instances bill', () => {
    expect(rateNow(live({}))).toBe('$0.204/h');
    expect(rateNow(live({ instances: { current: 0 } }))).toBe('$0/h');
    expect(rateNow(live({ billing: 'token' }))).toBe('per token');
    expect(rateNow(live({ price_per_hour: 'unknown' }))).toBe('rate unknown');
    expect(rateNow(live({ instances: null }))).toBe('rate unknown');
    const run = { billing: 'run', instances: null, price_per_hour: { usd: 32.7726 } };
    expect(rateNow(live({ ...run, state: 'training' }))).toBe('$32.7726/h');
    for (const ended of ['trained', 'stopped', 'failed']) expect(rateNow(live({ ...run, state: ended }))).toBe('$0/h');
    expect(rateNow(live({ ...run, state: 'down-incomplete' }))).toBe('$32.7726/h'); // its job may still run
    expect(rateNow(live({ ...run, state: 'training', price_per_hour: 'unknown' }))).toBe('rate unknown');
    expect(rateNow(live({ ...run, state: 'training', estimate: true }))).toBe('$32.7726/h (an estimate)'); // an EKS run
    expect(rateNow(live({ ...run, state: 'trained', estimate: true }))).toBe('$0/h');
    expect(rateNow(undefined)).toBe('');
});

test("stateText is the live state, else the index's, and each waiting plan", () => {
    const r = row('a-0a1b2c', [{ command: 'deploy', expires_at: '2026-10-21T10:30:00Z' }]);
    expect(stateText(r, live({}))).toBe('serving, deploy waiting for approval');
    expect(stateText(r)).toBe('initialized, deploy waiting for approval');
    expect(stateText({ ...row('b'), state: null })).toBe('');
});

test('waiting lists every plan, the soonest expiry first', () => {
    const rows = [
        row('late', [{ command: 'deploy', expires_at: '2026-10-21T10:30:00Z' }]),
        row('none'),
        row('soon', [{ command: 'down', expires_at: '2026-10-21T10:05:00Z' }]),
    ];
    expect(waiting(rows)).toEqual([
        { id: 'soon', command: 'down', expires_at: '2026-10-21T10:05:00Z' },
        { id: 'late', command: 'deploy', expires_at: '2026-10-21T10:30:00Z' },
    ]);
});

test('costLine says what each receipt shape gpubox ui sends holds, and no more', () => {
    const lines = [
        costLine(null, 'instances'), // a live training run or Bedrock deployment: no cost so far
        costLine({ usd: 0.42, endpoint_hours: 2.5, final: true }, 'instances'),
        costLine({ usd: null, endpoint_hours: 2.5, final: true }, 'instances'), // its rate was unknown
        costLine({ usd: 0.0102, endpoint_hours: 0.05, final: false }, 'instances'),
        costLine({ usd: null, endpoint_hours: 1.25, final: false }, 'instances'),
        costLine({ usd: 0.03, endpoint_hours: null, final: true }, 'token'), // tokens at the plan's rates: no bound
        costLine({ usd: null, endpoint_hours: null, final: true }, 'token'), // its tokens weren't read
        costLine({ usd: 1.5, endpoint_hours: null, final: true }, 'run'),
        costLine({ usd: null, endpoint_hours: 0, final: true }, 'run'), // a job went unpriced, no endpoint
        costLine({ usd: 1.23, endpoint_hours: null, final: false, basis: 'own-parts' }, 'instances'), // a cluster
        // audit 2026-11-17: a deleted cluster's receipt prices its own parts, so it is no upper bound on the cluster
        costLine({ usd: 3.0, endpoint_hours: null, final: true, basis: 'own-parts' }, 'instances'),
    ];
    expect(lines).toEqual([
        '',
        'Cost: at most $0.4200 (the receipt of its down)',
        'Cost: not priced, 2.5 endpoint hours (the receipt of its down)',
        "Cost so far: at most $0.0102 (0.05 endpoint hours; an upper bound, like gpubox down's receipt: time at zero " +
            "copies isn't subtracted)",
        'Cost: not priced, 1.25 endpoint hours so far',
        'Cost: $0.0300 for its tokens (the receipt of its down)',
        'Cost: not priced (the receipt of its down)',
        'Cost: at most $1.5000 (the receipt of its down)',
        'Cost: not priced (the receipt of its down)',
        "Cost: about $1.2300 for the cluster's own parts so far; its nodes bill on top",
        "Cost: about $3.0000 for the cluster's own parts (the receipt of its down); its nodes bill on top",
    ]);
});

test("commandsFor is the row's own, and nothing once it is deleted", () => {
    const r = row('a-0a1b2c');
    expect(commandsFor(r, 'serving')).toEqual(r.commands);
    expect(commandsFor(r, 'training')).toEqual(r.commands);
    expect(commandsFor(r, 'deleted')).toEqual([]);
    expect(commandsFor(r, 'initialized')).toEqual([]); // nothing deployed: each is not-deployed
    expect(commandsFor({ ...r, commands: [] }, 'serving')).toEqual([]); // a target this build lacks offers none
    expect(commandsFor(r, null)).toEqual(r.commands);
});

test('waitingLine names the plan that waits', () => {
    expect(waitingLine(row('a', [{ command: 'deploy', expires_at: '2026-10-21T10:30:00Z' }]))).toBe(
        'A deploy plan waits for your approval.',
    );
    expect(
        waitingLine(
            row('a', [
                { command: 'deploy', expires_at: '2026-10-21T10:30:00Z' },
                { command: 'down', expires_at: '2026-10-21T11:00:00Z' },
            ]),
        ),
    ).toBe('Plans wait for your approval: deploy, down.');
    expect(waitingLine(row('a'))).toBe('');
    expect(waitingLine(undefined)).toBe('');
});

test('tone gives each state family its own colour, grey for the rest', () => {
    const tones = ['serving', 'scaled-to-zero', 'waking', 'updating', 'stopped', 'failed'].map(tone);
    expect(new Set(tones).size).toBe(6);
    expect(tone('trained')).toBe(tone('serving'));
    expect(tone(null)).toBe(tone('stopped'));
    expect(tone('deleted')).toBe(tone('stopped'));
});
