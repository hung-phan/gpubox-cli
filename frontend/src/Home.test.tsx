// @vitest-environment happy-dom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, expect, test, vi } from 'vitest';
import { Home } from './Home';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PAYLOAD = '<img src=x onerror="document.body.dataset.pwned=\'1\'">';
const ID = 'odd id/0a1b2c'; // a name that must be encoded in a link
const PRICE = { usd: 0.204, source: 'static us-east-1 rate', as_of: '2026-10-11' };
const ROW = {
    id: ID,
    target: 'sagemaker',
    playground: true,
    logs: true,
    commands: [],
    model: PAYLOAD,
    app: PAYLOAD,
    state: 'serving',
    region: 'us-east-1',
    instance_type: 'ml.c6i.xlarge',
    price_per_hour: PRICE,
    awaiting_approval: [{ command: 'deploy', expires_at: '2026-10-21T10:30:00Z' }],
};
const GONE = { ...ROW, id: 'gone-0a1b2c', state: 'deleted', awaiting_approval: [] };
const STATUS = {
    v: 1,
    deployment: ID,
    target: 'sagemaker',
    billing: 'instances',
    state: 'serving',
    region: 'us-east-1',
    instance_type: 'ml.c6i.xlarge',
    price_per_hour: PRICE,
    copies: { current: 1, desired: 1 },
    instances: { current: 1, desired: 1 },
    lines: [],
    cost: { usd: 0.01, endpoint_hours: 0.05, final: false },
};
const STATUS_PATH = `/api/d/${encodeURIComponent(ID)}/status`;

// gpubox ui as the interfaces doc says it answers: each path's document, or the Error api.get throws.
function standIn(answers: Record<string, unknown>) {
    const calls: string[] = [];
    const get = async (path: string) => {
        calls.push(path);
        const a = answers[path];
        if (a instanceof Error) throw a;
        return a;
    };
    return { get, calls };
}

let unmount = () => {};
afterEach(() => {
    unmount();
    vi.useRealTimers();
});

async function show(get: (path: string) => Promise<unknown>) {
    const el = document.createElement('div');
    document.body.append(el);
    const root = createRoot(el);
    await act(async () => root.render(<Home get={get} />));
    unmount = () => act(() => root.unmount());
    return el;
}

const cells = (el: HTMLElement) =>
    [...el.querySelectorAll('tbody tr')].map((tr) => [...tr.querySelectorAll('td')].map((td) => td.textContent));

test("a row's planted markup is text, its links are encoded, and its state is live", async () => {
    const listed = { v: 1, deployments: [ROW, GONE], damaged: 2 };
    const { get, calls } = standIn({ '/api/deployments': listed, [STATUS_PATH]: STATUS });
    const el = await show(get);
    expect(el.querySelector('img')).toBeNull();
    const damaged = el.querySelector('p a[href="/approve"]')!;
    expect(damaged.parentElement!.textContent).toBe(
        "2 damaged plan record(s) can't be approved: refuse them in Approvals.",
    );
    expect(cells(el)[0]).toEqual([
        ID,
        PAYLOAD,
        'sagemaker',
        'serving, deploy waiting for approval',
        'ml.c6i.xlarge',
        '$0.204/h',
        'us-east-1',
    ]);
    expect(el.querySelector('td a')!.getAttribute('href')).toBe('/d/odd%20id%2F0a1b2c');
    const wait = el.querySelector('section a')!;
    expect(wait.getAttribute('href')).toBe('/approve#odd%20id%2F0a1b2c');
    expect(wait.textContent).toBe(`deploy for ${ID}, until 2026-10-21T10:30:00Z`);
    expect(calls).toEqual(['/api/deployments', STATUS_PATH]); // never the deleted one's status
    expect(cells(el)[1][5]).toBe('');
});

test('Refresh reads the list and each status again', async () => {
    const { get, calls } = standIn({ '/api/deployments': { v: 1, deployments: [ROW] }, [STATUS_PATH]: STATUS });
    const el = await show(get);
    await act(async () => el.querySelector('button')!.click());
    expect(calls).toEqual(['/api/deployments', STATUS_PATH, '/api/deployments', STATUS_PATH]);
});

test("a status error's cause fills the State cell, and a list error the message", async () => {
    const refused = new Error('no AWS credentials were found: run aws sso login', {
        cause: 'no AWS credentials were found',
    });
    const { get } = standIn({ '/api/deployments': { v: 1, deployments: [ROW] }, [STATUS_PATH]: refused });
    const el = await show(get);
    expect(cells(el)[0].slice(3, 6)).toEqual(['no AWS credentials were found', 'ml.c6i.xlarge', '']);
    const down = standIn({ '/api/deployments': new TypeError('Failed to fetch') });
    unmount();
    const gone = await show(down.get);
    expect(gone.querySelector('[role="status"]')!.textContent).toBe('Failed to fetch');
});

test('an empty list says how to start', async () => {
    const el = await show(standIn({ '/api/deployments': { v: 1, deployments: [], damaged: 0 } }).get);
    expect(cells(el)).toEqual([
        [
            'No deployments yetAsk your coding agent to deploy a model into this account. It files a plan, you ' +
                'approve it under Approvals, and the deployment appears here.',
        ],
    ]);
    expect(el.querySelector('section')).toBeNull();
    expect(el.querySelector('p a[href="/approve"]')).toBeNull(); // no damaged line
});

test('the list polls every 10 s without reading a status, until it is unmounted', async () => {
    vi.useFakeTimers();
    const answers: Record<string, unknown> = {
        '/api/deployments': { v: 1, deployments: [ROW] },
        [STATUS_PATH]: STATUS,
    };
    const { get, calls } = standIn(answers);
    const el = await show(get);
    expect(cells(el)[0][5]).toBe('$0.204/h');
    answers['/api/deployments'] = { v: 1, deployments: [{ ...ROW, state: 'deleted', awaiting_approval: [] }] };
    await act(async () => vi.advanceTimersByTime(10_000));
    expect(calls).toEqual(['/api/deployments', STATUS_PATH, '/api/deployments']);
    expect(cells(el)[0].slice(3, 6)).toEqual(['deleted', 'ml.c6i.xlarge', '']); // gpubox down ended it: no stale rate
    unmount();
    unmount = () => {};
    vi.advanceTimersByTime(30_000);
    expect(calls).toHaveLength(3);
});

test('a live read the polled state no longer matches goes, so a started row never shows $0/h', async () => {
    vi.useFakeTimers();
    const stopped = { ...ROW, state: 'scaled-to-zero', awaiting_approval: [] };
    const answers: Record<string, unknown> = {
        '/api/deployments': { v: 1, deployments: [stopped] },
        [STATUS_PATH]: { ...STATUS, state: 'scaled-to-zero', instances: { current: 0, desired: 0 } },
    };
    const el = await show(standIn(answers).get);
    expect(cells(el)[0].slice(3, 6)).toEqual(['scaled-to-zero', 'ml.c6i.xlarge', '$0/h']);
    await act(async () => vi.advanceTimersByTime(10_000)); // the same state: the live read stays
    expect(cells(el)[0][5]).toBe('$0/h');
    answers['/api/deployments'] = { v: 1, deployments: [{ ...stopped, state: 'serving' }] }; // gpubox start, approved
    await act(async () => vi.advanceTimersByTime(10_000));
    expect(cells(el)[0].slice(3, 6)).toEqual(['serving', 'ml.c6i.xlarge', '']); // until Refresh reads it again
});

test('a live read that found the change itself (an idle scale-in) stays when the poll sees it', async () => {
    vi.useFakeTimers();
    const answers: Record<string, unknown> = {
        '/api/deployments': { v: 1, deployments: [ROW] },
        [STATUS_PATH]: STATUS,
    };
    const el = await show(standIn(answers).get);
    answers[STATUS_PATH] = { ...STATUS, state: 'scaled-to-zero', instances: { current: 0, desired: 0 } };
    await act(async () => el.querySelector('button')!.click()); // Refresh: the read sees the scale-in, and status writes it to the index
    answers['/api/deployments'] = { v: 1, deployments: [{ ...ROW, state: 'scaled-to-zero' }] };
    await act(async () => vi.advanceTimersByTime(10_000));
    expect(cells(el)[0].slice(3, 6)).toEqual(['scaled-to-zero, deploy waiting for approval', 'ml.c6i.xlarge', '$0/h']);
});

test('a live read of a state the index never shows (updating) stays while the polled row still says serving', async () => {
    vi.useFakeTimers();
    const answers: Record<string, unknown> = {
        '/api/deployments': { v: 1, deployments: [ROW] },
        [STATUS_PATH]: { ...STATUS, state: 'updating' },
    };
    const el = await show(standIn(answers).get);
    await act(async () => vi.advanceTimersByTime(10_000)); // the index still says serving, as at the read
    expect(cells(el)[0][3]).toBe('updating, deploy waiting for approval');
    answers['/api/deployments'] = { v: 1, deployments: [{ ...ROW, state: 'scaled-to-zero' }] }; // the index moved on
    await act(async () => vi.advanceTimersByTime(10_000));
    expect(cells(el)[0][3]).toBe('scaled-to-zero, deploy waiting for approval');
});
