import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

const state = { status: { enabled: true }, skills: null, role: 'candidate' }

vi.mock('../api', () => ({
    api: vi.fn(async (path, options) => {
        if (path === '/screening/status') {
            if (!state.status.enabled) throw Object.assign(new Error('Resource not found.'), { status: 404 })
            return state.status
        }
        if (path === '/me/skills') return state.skills
        if (path === '/me/profile-suggestion') return { state: 'none', suggestion: null }
        if (path === '/me/skills/corrections') {
            const hide = options.method === 'POST'
            state.skills = {
                ...state.skills,
                skills: state.skills.skills.map((s) => (s.esco_uri === options.body.esco_uri ? { ...s, hidden: hide } : s)),
            }
            return { esco_uri: options.body.esco_uri, hidden: hide }
        }
        throw new Error(`unexpected ${path}`)
    }),
}))
vi.mock('../session', () => ({
    useSession: () => ({
        isLoggedIn: true,
        isCandidate: state.role === 'candidate',
        isEmployer: state.role === 'employer',
        isAdmin: state.role === 'admin',
        user: { role: state.role, email: 'x@example.com' },
    }),
}))
vi.mock('../chat/VirtualAssistant', () => ({ default: () => null }))

const { api } = await import('../api')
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
    state.role = 'candidate'
    api.mockClear()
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
            passage_title: null,
            passage_url: null,
            passage_licence: null,
            hidden: false,
        },
        {
            label: 'Django',
            esco_uri: 'u2',
            span: 'Django',
            sentence: 'Built APIs in Python and Django.',
            source: 'resolved',
            score: 0.7,
            passage_title: 'Django (web framework)',
            passage_url: 'https://en.wikipedia.org/wiki/Django_(web_framework)',
            passage_licence: 'CC BY-SA 4.0',
            hidden: false,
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
        expect(el.textContent).toContain('2skills found')
        expect(el.textContent).toContain('on Wikipedia (CC BY-SA 4.0)')
    })

    it('hides a skill and lists it under hidden skills', async () => {
        state.status = { enabled: true }
        state.skills = READY
        const el = await mount(<SkillsPage />)
        expect(el.querySelector('details')).toBeNull()
        await act(async () => el.querySelector('button[aria-label="Hide Django"]').click())
        expect(api).toHaveBeenCalledWith('/me/skills/corrections', { method: 'POST', body: { esco_uri: 'u2' } })
        const hidden = el.querySelector('details')
        expect(hidden.querySelector('summary').textContent).toBe('Hidden skills (1)')
        expect(hidden.textContent).toContain('Django')
        expect(el.textContent).toContain('1skills found')
        await act(async () => hidden.querySelector('button[aria-label="Show again Django"]').click())
        expect(api).toHaveBeenCalledWith('/me/skills/corrections', { method: 'DELETE', body: { esco_uri: 'u2' } })
        expect(el.querySelector('details')).toBeNull()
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
    const shell = () => (
        <Shell path="/jobs" theme="light" toggleTheme={() => {}}>
            <p />
        </Shell>
    )
    const navLabels = (el) => [...el.querySelectorAll('.shell-sidebar .shell-item')].map((a) => a.textContent)

    it('hides Skills, Applications and Admin when the status endpoint answers 404', async () => {
        state.status = { enabled: false }
        let el = await mount(shell())
        expect(navLabels(el)).not.toContain('Skills')
        expect(navLabels(el)).not.toContain('Applications')
        act(() => root.unmount())
        state.role = 'admin'
        el = await mount(shell())
        expect(navLabels(el)).not.toContain('Admin')
        act(() => root.unmount())
        resetScreeningStatus()
        state.status = { enabled: true }
        el = await mount(shell())
        expect(navLabels(el)).toContain('Admin')
    })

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
        expect(navLabels(el)).toContain('Applications')
    })
})
