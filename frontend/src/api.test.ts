import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { afterAll, beforeAll, expect, test } from 'vitest';
import { get } from './api';

// A real loopback server answering as gpubox ui does: JSON, and {error} on a refusal.
const server = createServer((req, res) => {
    const [status, body] =
        req.url === '/ok'
            ? [200, { v: 1, deployments: [] }]
            : [401, { error: { code: 'no-session', cause: 'no valid session cookie', fix: 'open the link' } }];
    res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
});
const at = (path: string) => `http://127.0.0.1:${(server.address() as AddressInfo).port}${path}`;

beforeAll(() => new Promise<void>((done) => server.listen(0, '127.0.0.1', done)));
afterAll(() => new Promise<void>((done) => server.close(() => done())));

test('an OK answer is its JSON', async () => {
    expect(await get(at('/ok'))).toEqual({ v: 1, deployments: [] });
});

test("a refusal throws its cause and fix, the cause alone as the Error's cause", async () => {
    const e = await get(at('/api/deployments')).catch((x) => x);
    expect(e.message).toBe('no valid session cookie: open the link');
    expect(e.cause).toBe('no valid session cookie');
});
