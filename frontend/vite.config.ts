import { appendFileSync, readFileSync } from 'node:fs';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vitest/config';

// Tailwind's generated CSS (its preflight included) is in the bundle, but Vite's licence file lists only the packages
// of the JS chunks: add Tailwind's in the same shape, once the file is written. Its CSS banner keeps the licence name
// but not the link (nothing in the bundle names a remote URL: tests/unit/test_frontend_bundle.py).
const tw = `${import.meta.dirname}/node_modules/tailwindcss`;
const tailwindLicense = {
    name: 'tailwind-license',
    generateBundle(_: unknown, bundle: Record<string, { type: string; fileName: string; source?: unknown }>) {
        for (const a of Object.values(bundle))
            if (a.type === 'asset' && a.fileName.endsWith('.css'))
                a.source = String(a.source).replace(' | https://tailwindcss.com', '');
    },
    writeBundle({ dir }: { dir?: string }) {
        const { version, license } = JSON.parse(readFileSync(`${tw}/package.json`, 'utf-8'));
        const text = readFileSync(`${tw}/LICENSE`, 'utf-8').trim();
        appendFileSync(`${dir}/licenses.md`, `\n## tailwindcss - ${version} (${license})\n\n${text}\n`);
    },
};

// The bundle gpubox ui serves (src/gpubox/ui/server.py): built into the package and committed, so installing gpubox
// needs no Node. _page() swaps the nonce placeholder for each page's own.
export default defineConfig({
    plugins: [tailwindcss(), tailwindLicense],
    html: { cspNonce: '{{nonce}}' },
    build: {
        outDir: '../src/gpubox/ui/static/app',
        emptyOutDir: true,
        license: { fileName: 'licenses.md' },
    },
    test: {
        environment: 'node',
        coverage: {
            enabled: true,
            provider: 'v8',
            include: ['src/**/*.{ts,tsx}'],
            exclude: ['src/**/*.test.{ts,tsx}'],
            reportsDirectory: '../build/frontend-coverage',
            thresholds: { lines: 95, functions: 95, perFile: true },
        },
    },
});
