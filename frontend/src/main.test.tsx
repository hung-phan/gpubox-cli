// @vitest-environment happy-dom
import { act } from 'react';
import { expect, test } from 'vitest';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

test("the entry renders the app for this page's path into #root", async () => {
    history.replaceState(null, '', '/nope'); // no screen there, so nothing is read
    const root = document.createElement('div');
    root.id = 'root';
    document.body.append(root);
    await act(async () => {
        await import('./main');
    });
    expect(root.textContent).toBe('gpuboxApprovalsNot found');
});
