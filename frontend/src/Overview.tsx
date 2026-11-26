import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { type Cost, type Get, NO_STATUS, type Row, commandsFor, costLine, tone, waitingLine } from './lib';

const STATUS_MS = 30_000; // gpubox status reads AWS: not while the tab is hidden
const EVENTS_MS = 5_000; // events are a local file
const MORE_LOGS = (id: string) => `For more: gpubox logs -d ${id} --since 2h`;

type Lines = { lines: string[]; more: number };
type StatusDoc = { state: string | null; billing: string; lines: string[]; cost: Cost };

// One deployment: its gpubox status lines and cost, a waiting plan, the commands that change it, its recent events,
// and its logs when the person asks for them (a CloudWatch read). A read that fails says why in its own place.
export function Overview({ id, get }: { id: string; get: Get }) {
    const api = `/api/d/${encodeURIComponent(id)}`;
    const [status, setStatus] = useState<StatusDoc | string | null>(null);
    const [row, setRow] = useState<Row>();
    const [events, setEvents] = useState<Lines | string | null>(null);
    const [logs, setLogs] = useState<string[]>([]);
    const [logsNote, setLogsNote] = useState(MORE_LOGS(id));
    const [busy, setBusy] = useState(false);
    const [loading, setLoading] = useState(false);
    const sent = useRef<Record<string, number>>({});

    // A path's answer (an error as its message), or null when a newer read of that path was sent since: a timer's read
    // and Refresh can overlap, and the older answer must never land last.
    async function read(path: string) {
        const n = (sent.current[path] = (sent.current[path] ?? 0) + 1);
        const got = await get(path).catch((e: Error) => e.message);
        return n === sent.current[path] ? got : null;
    }

    async function readStatus() {
        const got = await read(`${api}/status`);
        if (got !== null) setStatus(got);
        const doc = await read('/api/deployments');
        if (doc !== null && typeof doc === 'object') setRow(doc.deployments.find((r: Row) => r.id === id));
    }

    async function readEvents() {
        const got = await read(`${api}/events`);
        if (got !== null) setEvents(got);
    }

    async function loadLogs() {
        setLoading(true);
        setLogsNote('Reading the last 30 minutes from CloudWatch...');
        const doc = await read(`${api}/logs`);
        setLoading(false);
        if (doc === null) return; // a newer Load answers instead
        if (typeof doc === 'string') return setLogsNote(doc);
        setLogs(doc.lines);
        const dropped = doc.more ? ' (the newest; older ones were left out)' : '';
        setLogsNote(`${doc.lines.length} line(s) since ${doc.from}${dropped}. ${MORE_LOGS(id)}`);
    }

    async function refresh() {
        setBusy(true);
        await Promise.all([readStatus(), readEvents()]);
        setBusy(false);
    }

    // an Effect Event: the effect runs once, on mount, so it needn't depend on the functions each render makes anew
    const start = useEffectEvent(() => {
        refresh();
        const shown = () => document.hidden || readStatus();
        const timers = [setInterval(shown, STATUS_MS), setInterval(readEvents, EVENTS_MS)];
        document.addEventListener('visibilitychange', shown); // back on the tab: read it once
        return () => {
            timers.forEach(clearInterval);
            document.removeEventListener('visibilitychange', shown);
        };
    });
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the mount's read shows busy at once, by design
    useEffect(() => start(), []);

    const s = typeof status === 'object' ? status : null;
    const waits = waitingLine(row);
    const state = s?.state ?? row?.state ?? null;
    const deployed = row && !NO_STATUS.has(state ?? ''); // in the cloud: its playground and logs can answer
    const commands = row ? commandsFor(row, state) : [];
    return (
        <>
            <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex min-w-0 flex-wrap items-center gap-3">
                    <h2 className="font-mono text-2xl font-semibold tracking-tight wrap-anywhere">{id}</h2>
                    {state && (
                        <span className={`badge ${tone(state)}`}>
                            <span aria-hidden="true" className="size-1.5 rounded-full bg-current" />
                            {state}
                        </span>
                    )}
                </div>
                <p className="flex flex-wrap items-center gap-2">
                    {deployed && row.playground && (
                        <a href={`/d/${encodeURIComponent(id)}/playground`} className="btn btn-primary">
                            Open the playground
                        </a>
                    )}{' '}
                    <button
                        type="button"
                        className="btn"
                        onClick={() => {
                            setBusy(true);
                            refresh();
                        }}
                        disabled={busy}
                    >
                        {busy && <span aria-hidden="true" className="spin" />}
                        Refresh
                    </button>
                </p>
            </div>
            {waits && (
                <p className="rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
                    {waits}{' '}
                    <a href={`/approve#${encodeURIComponent(id)}`} className="font-semibold underline">
                        Review it under Approvals
                    </a>
                </p>
            )}
            <div className="grid gap-6 lg:grid-cols-2">
                {/* with no command to show (a record with nothing deployed), the status keeps the whole row */}
                <div className={`card space-y-3 ${commands.length > 0 ? '' : 'lg:col-span-2'}`}>
                    <h3 className="card-title">Status</h3>
                    {status === null && (
                        <p className="muted" aria-hidden="true">
                            <span className="skeleton w-40" />
                        </p>
                    )}
                    <pre className="status mono">{typeof status === 'string' ? status : s?.lines.join('\n')}</pre>
                    <p className="text-sm font-medium empty:hidden">{costLine(s?.cost ?? null, s?.billing ?? null)}</p>
                </div>
                {commands.length > 0 && (
                    <div className="card space-y-3">
                        <h3 className="card-title">Commands</h3>
                        <p className="muted">
                            To change it, ask your coding agent or run one of these in your terminal. Status and logs
                            only read; each of the others files a plan you approve under Approvals.
                        </p>
                        <pre className="commands mono">{commands.join('\n')}</pre>
                    </div>
                )}
            </div>
            <div className="card space-y-3">
                <h3 className="card-title">Events</h3>
                {typeof events === 'object' && events?.more ? (
                    <p className="muted">{`${events.more} older events: gpubox events -d ${id} shows them all.`}</p>
                ) : null}
                {events === null && <p className="muted">Reading its events...</p>}
                <pre className="events mono">{typeof events === 'string' ? events : events?.lines.join('\n')}</pre>
            </div>
            {deployed && row.logs && (
                <div className="card space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                        <h3 className="card-title mb-0">Logs</h3>
                        <button type="button" className="btn" onClick={loadLogs} disabled={loading}>
                            {loading && <span aria-hidden="true" className="spin" />}
                            Load the last 30 minutes
                        </button>
                    </div>
                    <p role="status" className="muted">
                        {logsNote}
                    </p>
                    <pre className="logs mono">{logs.join('\n')}</pre>
                </div>
            )}
        </>
    );
}
