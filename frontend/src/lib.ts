// The screens' pure parts, over the interfaces doc's shapes (GET /api/deployments' rows, GET /api/d/<id>/status).
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- parsed JSON, read by key at each call site
export type Get = (path: string) => Promise<any>;
export type Waits = { command: string; expires_at: string };
export type Row = {
    id: string;
    target: string | null;
    playground: boolean; // what its target offers, from the server (targets.offers)
    logs: boolean;
    commands: string[];
    model: string | null;
    app: string | null;
    state: string | null;
    region: string | null;
    instance_type: string | null;
    price_per_hour: unknown;
    awaiting_approval: Waits[];
};
export type Status = {
    state: string | null;
    target: string | null;
    billing: string; // "instances", "token" or "run" (targets.offers)
    estimate?: boolean; // its rate is an estimate (targets.offers)
    instance_type: string | null;
    price_per_hour: { usd: number } | string | null;
    instances: { current: number } | null;
};
// `basis` (targets.offers.CostBasis): "upper-bound" or "own-parts". A deleted cluster's receipt carries "own-parts"
// too, because what it priced is the cluster's own parts and not the nodes (ui.deployment_routes._cost).
export type Cost = { usd: number | null; endpoint_hours: number | null; final: boolean; basis?: string } | null;
const RUN_ENDED = new Set(['trained', 'stopped', 'failed']); // a training run whose job is over bills nothing
// Nothing in the cloud: no status to read, no command that isn't refused as not-deployed, no logs, no playground.
export const NO_STATUS = new Set(['deleted', 'initialized']);

// What it bills now: the instances running at the deployed rate. A training run's status counts no instances: its
// job runs one (train.py's InstanceCount) until it ends (a down that didn't finish may still bill).
export function rateNow(s?: Status): string {
    if (!s) return '';
    if (s.billing === 'token') return 'per token';
    const p = s.price_per_hour;
    if (typeof p !== 'object' || p === null) return 'rate unknown';
    const about = s.estimate ? ' (an estimate)' : '';
    if (s.billing === 'run') return RUN_ENDED.has(s.state ?? '') ? '$0/h' : `$${+p.usd.toFixed(4)}/h${about}`;
    if (!s.instances) return 'rate unknown';
    return `$${+(s.instances.current * p.usd).toFixed(4)}/h`;
}

export function stateText(row: Row, s?: Status): string {
    const waits = row.awaiting_approval.map((w) => `${w.command} waiting for approval`);
    return [s?.state ?? row.state, ...waits].filter(Boolean).join(', ');
}

export function waiting(rows: Row[]): ({ id: string } & Waits)[] {
    return rows
        .flatMap((r) => r.awaiting_approval.map((w) => ({ id: r.id, ...w })))
        .sort((a, b) => a.expires_at.localeCompare(b.expires_at));
}

// The cost as gpubox down's receipt counts it, in its precision: an endpoint's upper bound (its endpoint hours at the
// rate), or a removed Bedrock deployment's tokens at the plan's rates, which bound nothing. `billing` is the status's.
export function costLine(cost: Cost, billing: string | null): string {
    if (!cost) return '';
    const end = cost.final ? ' (the receipt of its down)' : ' so far';
    if (cost.usd === null) {
        const hours = cost.endpoint_hours ? `, ${cost.endpoint_hours} endpoint hours` : ''; // a training run's are 0
        return `Cost: not priced${hours}${end}`;
    }
    const usd = `$${cost.usd.toFixed(4)}`;
    if (billing === 'token') return `Cost: ${usd} for its tokens${end}`;
    // before `final`: a cluster's own parts are no upper bound on it, deleted or not, because its nodes billed too
    if (cost.basis === 'own-parts')
        return `Cost: about ${usd} for the cluster's own parts${end}; its nodes bill on top`;
    if (cost.final) return `Cost: at most ${usd}${end}`;
    return (
        `Cost so far: at most ${usd} (${cost.endpoint_hours} endpoint hours; an upper bound, like gpubox down's ` +
        "receipt: time at zero copies isn't subtracted)"
    );
}

// The commands that read or change it, for the person's own terminal: its target's (the row's), none once it is deleted.
export function commandsFor(row: Row, state: string | null): string[] {
    return NO_STATUS.has(state ?? '') ? [] : row.commands;
}

export function waitingLine(row?: Row): string {
    const cmds = row?.awaiting_approval.map((w) => w.command) ?? [];
    if (cmds.length < 2) return cmds.length ? `A ${cmds[0]} plan waits for your approval.` : '';
    return `Plans wait for your approval: ${cmds.join(', ')}.`;
}

// A state's badge colours, in full class names (Tailwind keeps only the names it finds in the source): serving green,
// scaled to zero sky, waking amber, on its way violet, at rest grey, failed red. A state this build doesn't know is grey.
const TONES: [string[], string][] = [
    [
        ['serving', 'trained'],
        'bg-emerald-50 text-emerald-700 ring-emerald-600/20 dark:bg-emerald-500/10 dark:text-emerald-300 dark:ring-emerald-400/30',
    ],
    [
        ['scaled-to-zero'],
        'bg-sky-50 text-sky-700 ring-sky-600/20 dark:bg-sky-500/10 dark:text-sky-300 dark:ring-sky-400/30',
    ],
    [
        ['waking'],
        'bg-amber-50 text-amber-800 ring-amber-600/30 dark:bg-amber-500/10 dark:text-amber-300 dark:ring-amber-400/30',
    ],
    [
        ['deploying', 'creating', 'updating', 'training'],
        'bg-violet-50 text-violet-700 ring-violet-600/20 dark:bg-violet-500/10 dark:text-violet-300 dark:ring-violet-400/30',
    ],
    [
        ['failed', 'down-incomplete'],
        'bg-red-50 text-red-700 ring-red-600/20 dark:bg-red-500/10 dark:text-red-300 dark:ring-red-400/30',
    ],
];
const REST = 'bg-zinc-100 text-zinc-700 ring-zinc-500/20 dark:bg-zinc-500/10 dark:text-zinc-300 dark:ring-zinc-400/30';

export function tone(state: string | null): string {
    return TONES.find(([states]) => states.includes(state ?? ''))?.[1] ?? REST;
}
