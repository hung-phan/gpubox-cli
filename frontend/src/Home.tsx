import { useEffect, useEffectEvent, useState } from 'react';
import { type Get, NO_STATUS, type Row, type Status, rateNow, stateText, tone, waiting } from './lib';

const POLL_MS = 10_000;
const WIDTHS = ['7rem', '11rem', '4rem', '5rem', '6rem', '4rem', '5rem']; // a skeleton cell per column, in its order

// The plans waiting for approval (and how many records are damaged), then the deployments. The list is local files,
// so it polls; each live status reads AWS, so only on open and on Refresh, one at a time.
export function Home({ get }: { get: Get }) {
    const [doc, setDoc] = useState<{ deployments: Row[]; damaged: number } | null>(null);
    const [live, setLive] = useState<Record<string, { s: Status | string; was: string | null }>>({});
    const [busy, setBusy] = useState(false);
    const [msg, setMsg] = useState('');

    async function list(): Promise<Row[]> {
        try {
            const got = await get('/api/deployments');
            // A live read goes once the index moves away from the state it had at the read (a stop, a start or a down since):
            // a stopped row never shows its old rate, nor a started one $0/h, until Refresh reads it again. gpubox status
            // writes the state it reads into the index, so a read's own change (an idle scale-in) keeps it.
            const now = new Map((got.deployments as Row[]).map((r) => [r.id, r.state]));
            setLive((cur) =>
                Object.fromEntries(
                    Object.entries(cur).filter(
                        ([id, l]) => typeof l.s === 'string' || [l.was, l.s.state].includes(now.get(id) ?? null),
                    ),
                ),
            );
            setDoc(got);
            setMsg('');
            return got.deployments;
        } catch (e) {
            setMsg((e as Error).message);
            return [];
        }
    }

    async function refresh() {
        setBusy(true);
        for (const r of await list()) {
            if (NO_STATUS.has(r.state ?? '')) continue;
            let s: Status | string;
            try {
                s = await get(`/api/d/${encodeURIComponent(r.id)}/status`);
            } catch (e) {
                s = String((e as Error).cause ?? (e as Error).message);
            }
            setLive((cur) => ({ ...cur, [r.id]: { s, was: r.state ?? null } }));
        }
        setBusy(false);
    }

    // an Effect Event: the effect runs once, on mount, so it needn't depend on the functions each render makes anew
    const start = useEffectEvent(() => {
        refresh();
        return setInterval(list, POLL_MS);
    });
    useEffect(() => {
        // eslint-disable-next-line react-hooks/set-state-in-effect -- the mount's read shows busy at once, by design
        const timer = start();
        return () => clearInterval(timer);
    }, []);

    const rows = doc?.deployments;
    const waits = waiting(rows ?? []);
    return (
        <>
            {doc && doc.damaged > 0 && (
                <p className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/50 dark:text-red-200">
                    <a href="/approve" className="font-semibold underline">
                        {doc.damaged} damaged plan record(s)
                    </a>{' '}
                    can't be approved: refuse them in Approvals.
                </p>
            )}
            {waits.length > 0 && (
                <section className="card border-amber-300 bg-amber-50/60 dark:border-amber-800 dark:bg-amber-950/30">
                    <h2 className="mb-2 text-sm font-semibold text-amber-900 dark:text-amber-200">
                        Waiting for approval
                    </h2>
                    <ul className="space-y-1 text-sm">
                        {waits.map((w) => (
                            <li key={`${w.id} ${w.command} ${w.expires_at}`}>
                                <a href={`/approve#${encodeURIComponent(w.id)}`} className="link">
                                    {w.command} for {w.id}, until {w.expires_at}
                                </a>
                            </li>
                        ))}
                    </ul>
                </section>
            )}
            <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-2xl font-semibold tracking-tight">Deployments</h2>
                <button type="button" className="btn" onClick={refresh} disabled={busy}>
                    {busy && <span aria-hidden="true" className="spin" />}
                    Refresh
                </button>
            </div>
            <div className="overflow-x-auto rounded-xl border border-zinc-200 bg-white shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
                <table className="w-full text-left text-sm">
                    {/* an empty list needs no column labels: the panel says what to do instead */}
                    <thead
                        className="border-b border-zinc-200 bg-zinc-50 text-xs tracking-wider text-zinc-500 uppercase dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-400"
                        hidden={rows?.length === 0}
                    >
                        <tr className="[&>th]:px-4 [&>th]:py-3 [&>th]:font-semibold">
                            <th>ID</th>
                            <th>Model</th>
                            <th>Target</th>
                            <th>State</th>
                            <th>Instance</th>
                            <th className="text-right">Now</th>
                            <th>Region</th>
                        </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800 [&_td]:px-4 [&_td]:py-3">
                        {!doc &&
                            !msg &&
                            // the table keeps its shape while the first read is in flight, so nothing jumps when rows land
                            [0, 1, 2].map((i) => (
                                <tr key={i} aria-hidden="true">
                                    {WIDTHS.map((w, c) => (
                                        <td key={c}>
                                            <span className="skeleton" style={{ width: w }} />
                                        </td>
                                    ))}
                                </tr>
                            ))}
                        {rows?.length === 0 && (
                            <tr>
                                <td colSpan={7} className="px-4 py-12 text-center">
                                    <p className="font-medium">No deployments yet</p>
                                    <p className="muted mt-2">
                                        Ask your coding agent to deploy a model into this account. It files a plan, you
                                        approve it under Approvals, and the deployment appears here.
                                    </p>
                                </td>
                            </tr>
                        )}
                        {rows?.map((r) => {
                            const got = live[r.id]?.s;
                            const s = typeof got === 'object' ? got : undefined;
                            return (
                                <tr key={r.id} className="hover:bg-zinc-50 dark:hover:bg-zinc-800/50">
                                    <td className="wrap-anywhere">
                                        <a href={`/d/${encodeURIComponent(r.id)}`} className="link font-mono">
                                            {r.id}
                                        </a>
                                    </td>
                                    <td className="wrap-anywhere">{r.model}</td>
                                    <td className="whitespace-nowrap text-zinc-600 dark:text-zinc-400">{r.target}</td>
                                    <td>
                                        {typeof got === 'string' ? (
                                            <span className="text-red-700 dark:text-red-300">{got}</span>
                                        ) : (
                                            <span className={`badge ${tone(s?.state ?? r.state)}`}>
                                                <span aria-hidden="true" className="size-1.5 rounded-full bg-current" />
                                                {stateText(r, s)}
                                            </span>
                                        )}
                                    </td>
                                    <td className="font-mono text-xs whitespace-nowrap">
                                        {s?.instance_type ?? r.instance_type}
                                    </td>
                                    <td className="text-right font-mono text-xs whitespace-nowrap">{rateNow(s)}</td>
                                    <td className="whitespace-nowrap text-zinc-600 dark:text-zinc-400">{r.region}</td>
                                </tr>
                            );
                        })}
                    </tbody>
                </table>
            </div>
            <p role="status" className="muted">
                {busy ? "Reading each deployment's status..." : msg}
            </p>
        </>
    );
}
