// ts-jest only transpiles (isolatedModules in tsconfig), to CommonJS for jest; `npm test` type-checks first with tsc
module.exports = {
    testEnvironment: 'node',
    roots: ['<rootDir>/test'],
    transform: { '^.+\\.ts$': ['ts-jest', { tsconfig: { module: 'commonjs', moduleResolution: 'node10' } }] },
};
