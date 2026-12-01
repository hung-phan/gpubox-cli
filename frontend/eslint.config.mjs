import { defineConfig } from 'eslint/config';
import prettier from 'eslint-config-prettier/flat';
import reactHooks from 'eslint-plugin-react-hooks';
import tseslint from 'typescript-eslint';

// What the CSP needs of the app's sources (spec 6): no markup or code sink, and no URL outside a test (api.test.ts
// calls its own loopback server).
const SINKS = [
    { selector: "JSXAttribute[name.name='dangerouslySetInnerHTML']", message: 'no markup sink: set text, not HTML' },
    {
        selector:
            'MemberExpression:matches([property.name=/^(innerHTML|outerHTML|insertAdjacentHTML)$/], [property.value=/^(innerHTML|outerHTML|insertAdjacentHTML)$/])',
        message: 'no markup sink: set textContent',
    },
];
const URLS = [
    { selector: 'Literal[value=/https?:\\/\\//]', message: 'the app names no URL: everything is same-origin' },
    {
        selector: 'TemplateElement[value.raw=/https?:\\/\\//]',
        message: 'the app names no URL: everything is same-origin',
    },
];

export default defineConfig([
    tseslint.configs.recommended,
    reactHooks.configs.flat.recommended,
    prettier,
    {
        rules: {
            '@typescript-eslint/no-unused-vars': 'warn',
            '@typescript-eslint/no-explicit-any': 'warn',
        },
    },
    {
        files: ['src/**'],
        rules: {
            'no-eval': 'error',
            'no-implied-eval': 'error',
            'no-new-func': 'error',
            'no-restricted-properties': [
                'error',
                { object: 'document', property: 'write' },
                { object: 'document', property: 'writeln' },
            ],
            'no-restricted-syntax': ['error', ...SINKS, ...URLS],
        },
    },
    {
        files: ['src/**/*.test.*'],
        rules: { 'no-restricted-syntax': ['error', ...SINKS] },
    },
]);
