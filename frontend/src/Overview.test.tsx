// @vitest-environment happy-dom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, expect, test, vi } from 'vitest';
import { Overview } from './Overview';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PAYLOAD = '<img src=x onerror="document.body.dataset.pwned=\'1\'">';
const ID = 'hero-0a1b2c';
const API = `/api/d/${ID}`;
const ROW = {
    id: ID,
    target: 'sagemaker',
    playground: true,
    logs: true,
    commands: ['status', 'logs --since 1h', 'stop', 'start', 'down'].map((v) => `gpubox ${v} -d ${ID}`),
    model: 'org/m',
    app: 'hero',
    state: 'serving',
    region: 'us-east-1',
    instance_type: 'ml.c6i.xlarge',
    price_per_hour: { usd: 0.204 },
    awaiting_approval: [{ command: 'deploy', expires_at: '2026-10-21T10:30:00Z' }],
};
const STATUS = {
    v: 1,
    deployment: ID,
    target: 'sagemaker',
    billing: 'instances',
    state: 'serving',
    region: 'us-east-1',
    instance_type: 'ml.c6i.xlarge',
    price_per_hour: { usd: 0.204 },
    copies: { current: 1, desired: 1 },
    instances: { current: 1, desired: 1 },
    lines: [`${ID}: serving, 1 of 1 copies`, `fix: ${PAYLOAD}`],
    cost: { usd: 0.0102, endpoint_hours: 0.05, final: false },
};
const EVENTS = { v: 1, lines: ['plan started', `model-load failed: ${PAYLOAD}`], more: 3 };
const LOGS = { v: 1, from: '2026-10-21T10:00:00Z', lines: ['t0  model    ready'], more: true };

// gpubox ui as the interfaces doc says it answers the four routes: each path's document, or the Error api.get throws,
// or (a function) an answer the test releases when it chooses.
function standIn(answers: Record<string, unknown>) {
    const calls: string[] = [];
    const get = async (path: string) => {
        calls.push(path);
        const a = answers[path];
        if (a instanceof Error) throw a;
        return typeof a === 'function' ? a() : a;
    };
    return { get, calls };
}
const routes = (more: Record<string, unknown> = {}) => ({
    [`${API}/status`]: STATUS,
    [`${API}/events`]: EVENTS,
    [`${API}/logs`]: LOGS,
    '/api/deployments': { v: 1, deployments: [ROW], damaged: 0 },
    ...more,
});

let unmount = () => {};
afterEach(() => {
    unmount();
    unmount = () => {};
    vi.useRealTimers();
});

async function show(get: (path: string) => Promise<unknown>) {
    const el = document.createElement('div');
    document.body.append(el);
    const root = createRoot(el);
    await act(async () => root.render(<Overview id={ID} get={get} />));
    unmount = () => act(() => root.unmount());
    return el;
}
const text = (el: HTMLElement, sel: string) => el.querySelector(sel)?.textContent;
const button = (el: HTMLElement, label: string) =>
    [...el.querySelectorAll('button')].find((b) => b.textContent === label)!;

test('status, events and the commands show as text, with the cost and the waiting plan', async () => {
    const el = await show(standIn(routes()).get);
    expect(el.querySelector('img')).toBeNull();
    expect(text(el, 'pre.status')).toBe(`${ID}: serving, 1 of 1 copies\nfix: ${PAYLOAD}`);
    expect(text(el, 'pre.events')).toBe(`plan started\nmodel-load failed: ${PAYLOAD}`);
    expect(el.textContent).toContain(`3 older events: gpubox events -d ${ID} shows them all.`);
    expect(el.textContent).toContain('Cost so far: at most $0.0102 (0.05 endpoint hours;');
    const waits = el.querySelector(`a[href="/approve#${ID}"]`)!;
    expect(waits.parentElement!.textContent).toBe('A deploy plan waits for your approval. Review it under Approvals');
    expect(text(el, 'pre.commands')).toContain(`gpubox down -d ${ID}`);
    expect(el.querySelector(`a[href="/d/${ID}/playground"]`)!.textContent).toBe('Open the playground');
    expect(text(el, 'pre.logs')).toBe(''); // no CloudWatch read until the person asks
});

test('Refresh reads the status and events again, and Load the logs', async () => {
    const { get, calls } = standIn(routes());
    const el = await show(get);
    expect(calls).toEqual([`${API}/status`, `${API}/events`, '/api/deployments']);
    await act(async () => button(el, 'Refresh').click());
    expect(calls.slice(3)).toEqual([`${API}/status`, `${API}/events`, '/api/deployments']);
    await act(async () => button(el, 'Load the last 30 minutes').click());
    await act(async () => button(el, 'Load the last 30 minutes').click());
    expect(calls.slice(6)).toEqual([`${API}/logs`, `${API}/logs`]);
    expect(text(el, 'pre.logs')).toBe('t0  model    ready');
    expect(text(el, '[role="status"]')).toBe(
        `1 line(s) since 2026-10-21T10:00:00Z (the newest; older ones were left out). For more: gpubox logs -d ${ID} --since 2h`,
    );
});

test("a status error's cause and fix replace its lines, and a logs error fills the note", async () => {
    const offline = new Error('no AWS credentials were found: run aws sso login', {
        cause: 'no AWS credentials were found',
    });
    const el = await show(standIn(routes({ [`${API}/status`]: offline, [`${API}/logs`]: offline })).get);
    expect(text(el, 'pre.status')).toBe('no AWS credentials were found: run aws sso login');
    expect(text(el, 'pre.commands')).toContain(`gpubox logs --since 1h -d ${ID}`); // the row still says what it is
    expect(el.textContent).not.toContain('Cost');
    await act(async () => button(el, 'Load the last 30 minutes').click());
    expect(text(el, '[role="status"]')).toBe('no AWS credentials were found: run aws sso login');
});

test('a deleted deployment lists no commands and an events error shows in their place', async () => {
    const gone = {
        ...STATUS,
        state: 'deleted',
        lines: [`${ID}: deleted`],
        cost: { usd: 0.42, endpoint_hours: 2.5, final: true },
    };
    const failed = new Error('internal error 1a2b: report it');
    const el = await show(standIn(routes({ [`${API}/status`]: gone, [`${API}/events`]: failed })).get);
    expect(el.querySelector('pre.commands')).toBeNull();
    expect(el.textContent).toContain('Cost: at most $0.4200 (the receipt of its down)');
    expect(text(el, 'pre.events')).toBe('internal error 1a2b: report it');
});

test('status re-reads every 30 s and events every 5 s, until it is unmounted', async () => {
    vi.useFakeTimers();
    const { get, calls } = standIn(routes());
    await show(get);
    await act(async () => vi.advanceTimersByTime(30_000));
    const count = (path: string) => calls.filter((c) => c === path).length;
    expect([count(`${API}/status`), count(`${API}/events`), count('/api/deployments')]).toEqual([2, 7, 2]);
    unmount();
    unmount = () => {};
    vi.advanceTimersByTime(60_000);
    expect(calls).toHaveLength(11);
});

test('Refresh and Load wait for their reads, and an older answer never replaces a newer one', async () => {
    vi.useFakeTimers();
    let release: (doc: unknown) => void = () => {};
    const held = () => new Promise((done) => (release = done));
    const answers: Record<string, unknown> = routes();
    const el = await show(standIn(answers).get);
    answers[`${API}/status`] = held;
    await act(async () => button(el, 'Refresh').click());
    expect(button(el, 'Refresh').disabled).toBe(true);
    answers[`${API}/status`] = { ...STATUS, lines: ['newer'] };
    await act(async () => vi.advanceTimersByTime(30_000)); // the timer's read, sent after Refresh's, answers first
    expect(text(el, 'pre.status')).toBe('newer');
    await act(async () => release({ ...STATUS, lines: ['older'] }));
    expect(text(el, 'pre.status')).toBe('newer');
    expect(button(el, 'Refresh').disabled).toBe(false);
    answers[`${API}/logs`] = held;
    await act(async () => button(el, 'Load the last 30 minutes').click());
    expect(button(el, 'Load the last 30 minutes').disabled).toBe(true);
    await act(async () => release(LOGS));
    expect(button(el, 'Load the last 30 minutes').disabled).toBe(false);
    expect(text(el, 'pre.logs')).toBe('t0  model    ready');
});

test('the 30 s status read skips a hidden tab, and reads once when the tab shows again', async () => {
    vi.useFakeTimers();
    let hidden = true;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden }); // happy-dom is always shown
    try {
        const { get, calls } = standIn(routes());
        await show(get);
        const reads = () => calls.filter((c) => c === `${API}/status`).length;
        await act(async () => vi.advanceTimersByTime(60_000));
        expect(reads()).toBe(1); // the one on open
        hidden = false;
        await act(async () => document.dispatchEvent(new Event('visibilitychange')));
        expect(reads()).toBe(2);
    } finally {
        Reflect.deleteProperty(document, 'hidden');
    }
});

test('a Bedrock deployment has no logs to load and takes status and down', async () => {
    const bedrock = {
        ...ROW,
        target: 'bedrock',
        logs: false,
        commands: [`gpubox status -d ${ID}`, `gpubox down -d ${ID}`],
        awaiting_approval: [],
    };
    const el = await show(
        standIn(
            routes({
                '/api/deployments': { v: 1, deployments: [bedrock], damaged: 0 },
                [`${API}/status`]: {
                    ...STATUS,
                    target: 'bedrock',
                    billing: 'token',
                    cost: { usd: 0.03, endpoint_hours: null, final: true },
                },
            }),
        ).get,
    );
    expect([...el.querySelectorAll('button')].map((b) => b.textContent)).toEqual(['Refresh']);
    expect(text(el, 'pre.commands')).toBe(`gpubox status -d ${ID}\ngpubox down -d ${ID}`);
    expect(el.textContent).toContain('Cost: $0.0300 for its tokens (the receipt of its down)');
});

test('a deployment never deployed offers no command, logs or playground, and a training run no playground', async () => {
    const fresh = { ...ROW, state: 'initialized' };
    const offline = new Error('no AWS credentials were found: run aws sso login');
    const el = await show(
        standIn(routes({ '/api/deployments': { v: 1, deployments: [fresh] }, [`${API}/status`]: offline })).get,
    );
    expect(el.querySelector('pre.commands')).toBeNull();
    expect(el.querySelector('a[href$="/playground"]')).toBeNull();
    expect([...el.querySelectorAll('button')].map((b) => b.textContent)).toEqual(['Refresh']);
    unmount();
    const run = {
        ...ROW,
        target: 'sagemaker-training',
        playground: false,
        commands: ['status', 'logs --since 1h', 'stop', 'down'].map((v) => `gpubox ${v} -d ${ID}`),
        state: 'training',
    };
    const training = { ...STATUS, target: 'sagemaker-training', billing: 'run', state: 'training', cost: null };
    const el2 = await show(
        standIn(routes({ '/api/deployments': { v: 1, deployments: [run] }, [`${API}/status`]: training })).get,
    );
    expect(el2.querySelector('a[href$="/playground"]')).toBeNull();
    expect(button(el2, 'Load the last 30 minutes')).toBeDefined();
    expect(text(el2, 'pre.commands')).not.toContain('gpubox start');
});

test('an EKS deployment gets the playground link and its commands from the row, not from its name', async () => {
    const eks = { ...ROW, target: 'eks', awaiting_approval: [] };
    const el = await show(
        standIn(routes({ '/api/deployments': { v: 1, deployments: [eks] }, [`${API}/status`]: STATUS })).get,
    );
    expect(el.querySelector(`a[href="/d/${ID}/playground"]`)).not.toBeNull();
    expect(text(el, 'pre.commands')).toBe(eks.commands.join('\n'));
    expect(button(el, 'Load the last 30 minutes')).toBeDefined();
    unmount();
    const none = { ...eks, playground: false, logs: false, commands: [] }; // a target the server knows nothing of
    const el2 = await show(
        standIn(routes({ '/api/deployments': { v: 1, deployments: [none] }, [`${API}/status`]: STATUS })).get,
    );
    expect(el2.querySelector('a[href$="/playground"]')).toBeNull();
    expect(el2.querySelector('pre.commands')).toBeNull();
});
