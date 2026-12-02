import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

const state = { status: { enabled: true }, skills: null }

vi.mock('../api', () => ({
    api: vi.fn(async (path) => {
        if (path === '/screening/status') {
            if (!state.status.enabled) throw Object.assign(new Error('Resource not found.'), { status: 404 })
            return state.status
        }
        if (path === '/me/skills') return state.skills
        throw new Error(`unexpected ${path}`)
    }),
}))
vi.mock('../session', () => ({
    useSession: () => ({ isLoggedIn: true, isCandidate: true, isEmployer: false, user: { role: 'candidate' } }),
}))
vi.mock('../chat/VirtualAssistant', () => ({ default: () => null }))

const { default: SkillsPage } = await import('./SkillsPage')
const { default: Shell } = await import('../Shell')
const { resetScreeningStatus } = await import('../screening')

globalThis.IS_REACT_ACT_ENVIRONMENT = true

let root
let host
afterEach(() => {
    act(() => root?.unmount())
    host?.remove()
    root = host = null
    resetScreeningStatus()
})

async function mount(element) {
    host = document.createElement('div')
    document.body.append(host)
    root = createRoot(host)
    await act(async () => root.render(element))
    await act(async () => {})
    return host
}

const READY = {
    state: 'ready',
    resolved: true,
    resume: { id: 'r1', filename: 'cv.pdf', text_status: 'done', text_failure: null, language_flag: null },
    skills: [
        {
            label: 'Python (computer programming)',
            esco_uri: 'u1',
            span: 'Python',
            sentence: 'Built APIs in Python and Django.',
            source: 'linked',
            score: 0.81,
        },
    ],
    unlinked: [{ span: 'AutoCAD', sentence: 'Used AutoCAD.', outcome: 'unresolvable' }],
    declared: [],
}

describe('SkillsPage', () => {
    it('shows each skill with its sentence and the terms not recognised', async () => {
        state.status = { enabled: true }
        state.skills = READY
        const el = await mount(<SkillsPage notFound={<p>not found</p>} />)
        expect(el.textContent).toContain('Python (computer programming)')
        expect(el.querySelector('mark').textContent).toBe('Python')
        expect(el.textContent).toContain('AutoCAD')
        expect(el.textContent).toContain('1skills found')
    })

    it('asks for a text PDF when the resume had no text', async () => {
        state.status = { enabled: true }
        state.skills = { ...READY, state: 'empty', skills: [], unlinked: [] }
        const el = await mount(<SkillsPage />)
        expect(el.textContent).toContain('could not find any text')
    })

    it('flags a resume that is not in English', async () => {
        state.status = { enabled: true }
        state.skills = { ...READY, resume: { ...READY.resume, language_flag: 'not_english' } }
        const el = await mount(<SkillsPage />)
        expect(el.textContent).toContain('does not look like it is in English')
    })

    it('renders the not-found page when screening is off', async () => {
        state.status = { enabled: false }
        const el = await mount(<SkillsPage notFound={<p>not found</p>} />)
        expect(el.textContent).toBe('not found')
    })
})

describe('Shell navigation', () => {
    it('lists Skills only when screening is on', async () => {
        state.status = { enabled: false }
        let el = await mount(
            <Shell path="/jobs" theme="light" toggleTheme={() => {}}>
                <p />
            </Shell>
        )
        expect(el.textContent).not.toContain('Skills')
        act(() => root.unmount())
        resetScreeningStatus()
        state.status = { enabled: true }
        el = await mount(
            <Shell path="/jobs" theme="light" toggleTheme={() => {}}>
                <p />
            </Shell>
        )
        expect(el.textContent).toContain('Skills')
    })
})
