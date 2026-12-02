// QA-only Vite config. Env: QA_REPO (checkout), QA_API (API origin), QA_UI_USERS (JSON label->email).
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
const here = path.dirname(fileURLToPath(import.meta.url))
const repo = process.env.QA_REPO
const fe = path.join(repo, 'frontend')
const req = createRequire(path.join(fe, 'package.json'))
const react = (await import(req.resolve('@vitejs/plugin-react'))).default
process.env.VITE_QA_USERS = process.env.QA_UI_USERS || '{}'
export default {
    root: here,
    plugins: [react()],
    resolve: {
        alias: [
            // harness files live outside frontend/, so resolve React from the checkout's modules
            { find: /^(react|react-dom)(\/.*)?$/, replacement: path.join(fe, 'node_modules', '$1') + '$2' },
            // the real session module is swapped for the QA stub (Clerk shell only)
            { find: '/@qa-src/session.jsx', replacement: path.resolve(here, 'session_stub.jsx') },
            { find: '/@qa-src', replacement: path.join(fe, 'src') },
            { find: /^\.\.?\/session$/, replacement: path.resolve(here, 'session_stub.jsx') },
        ],
        dedupe: ['react', 'react-dom'],
    },
    server: { port: Number(process.env.QA_UI_PORT || 5199), fs: { allow: [repo, '/'] },
              proxy: { '/api': process.env.QA_API } },
}
