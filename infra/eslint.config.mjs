import { defineConfig } from 'eslint/config';
import prettier from 'eslint-config-prettier/flat';
import tseslint from 'typescript-eslint';

export default defineConfig([
    { ignores: ['cdk.out', 'coverage'] },
    tseslint.configs.recommended,
    prettier,
    {
        rules: {
            '@typescript-eslint/no-unused-vars': 'warn',
            '@typescript-eslint/no-explicit-any': 'warn',
        },
    },
    // the tests walk the synthesized templates' untyped JSON
    { files: ['test/**'], rules: { '@typescript-eslint/no-explicit-any': 'off' } },
]);
