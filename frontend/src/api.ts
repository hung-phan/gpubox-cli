// A gpubox ui read. A non-OK answer is every route's {error}: it throws "<cause>: <fix>", with the cause alone as
// the Error's cause, for a cell that has room for one line.
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- parsed JSON, read by key at each call site
export async function get(path: string): Promise<any> {
    const r = await fetch(path);
    const doc = await r.json();
    if (!r.ok) throw new Error([doc.error.cause, doc.error.fix].filter(Boolean).join(': '), { cause: doc.error.cause });
    return doc;
}
