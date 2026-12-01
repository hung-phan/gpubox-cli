import { Home } from './Home';
import type { Get } from './lib';
import { Overview } from './Overview';

// Two screens by path, plain links between them (no router). `id` is the path's own, still encoded: gpubox ui serves
// this page only for an indexed deployment's ID, so it decodes.
export function App({ path, get }: { path: string; get: Get }) {
    const id = /^\/d\/([^/]+)$/.exec(path)?.[1];
    return (
        <>
            <header className="sticky top-0 z-10 border-b border-zinc-200 bg-white/90 backdrop-blur dark:border-zinc-800 dark:bg-zinc-900/90">
                <nav className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3 sm:px-6">
                    <a href="/" className="flex items-center gap-2.5 text-lg font-bold tracking-tight">
                        <img src="/mark.png" alt="" width="28" height="28" className="size-7" />
                        gpubox
                    </a>
                    <a href="/approve" className="btn">
                        Approvals
                    </a>
                </nav>
            </header>
            <main className="mx-auto max-w-6xl space-y-6 px-4 py-8 sm:px-6">
                {path === '/' ? (
                    <Home get={get} />
                ) : id ? (
                    <Overview id={decodeURIComponent(id)} get={get} />
                ) : (
                    <p className="card text-center text-zinc-600 dark:text-zinc-400">Not found</p>
                )}
            </main>
        </>
    );
}
