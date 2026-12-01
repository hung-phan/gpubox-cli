// @vitest-environment happy-dom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test } from 'vitest';
import { App } from './App';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

async function screen(path: string) {
    const calls: string[] = [];
    const get = async (p: string) => {
        calls.push(p);
        return { v: 1, deployments: [], lines: [], more: 0, cost: null }; // every route's shape at once, empty
    };
    const el = document.createElement('div');
    const root = createRoot(el);
    await act(async () => root.render(<App path={path} get={get} />));
    const seen = {
        text: el.textContent,
        links: [...el.querySelectorAll('a')].map((a) => [a.textContent, a.getAttribute('href')]),
    };
    act(() => root.unmount());
    return { ...seen, calls };
}

test('each path has its screen under the header', async () => {
    const header = [
        ['gpubox', '/'],
        ['Approvals', '/approve'],
    ];
    const home = await screen('/');
    expect(home.links).toEqual(header);
    expect(home.text).toContain('Deployments');
    expect(home.calls).toEqual(['/api/deployments']);
    const overview = await screen('/d/hero-0a1b2c');
    expect(overview.links).toEqual(header); // no row for it in the list: no playground to offer
    expect(overview.calls).toEqual(['/api/d/hero-0a1b2c/status', '/api/d/hero-0a1b2c/events', '/api/deployments']);
    for (const path of ['/nope', '/d/hero-0a1b2c/playground', '/d/']) {
        const other = await screen(path);
        expect(other.text).toBe('gpuboxApprovalsNot found');
        expect(other.calls).toEqual([]);
    }
});
