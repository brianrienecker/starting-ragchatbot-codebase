import js from '@eslint/js';
import globals from 'globals';

export default [
    js.configs.recommended,
    {
        languageOptions: {
            ecmaVersion: 2022,
            sourceType: 'module',
            globals: {
                ...globals.browser,
                marked: 'readonly'
            }
        },
        rules: {
            'no-unused-vars': ['warn', { argsIgnorePattern: '^_' }],
            'no-console': 'warn',
            'no-debugger': 'error',
            eqeqeq: ['error', 'always'],
            curly: ['error', 'multi-line'],
            'no-var': 'error',
            'prefer-const': ['warn', { destructuring: 'all' }]
        }
    }
];
