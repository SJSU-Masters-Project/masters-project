import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

// Each test sets `routes`: "METHOD /path" -> response body (or a function of the request options).
const state = { role: 'candidate', routes: {} }

vi.mock('../api', () => ({
    api: vi.fn(async (path, options = {}) => {
        if (path === '/screening/status') return { enabled: true, version: 'v1', agents: true, qualified: true }
        const hit = state.routes[`${options.method || 'GET'} ${path}`]
        if (hit === undefined) throw new Error(`unexpected ${options.method || 'GET'} ${path}`)
        return typeof hit === 'function' ? hit(options) : hit
    }),
    downloadFile: vi.fn(),
}))
vi.mock('../session', () => ({
    useSession: () => ({
        isLoggedIn: true,
        isCandidate: state.role === 'candidate',
        isEmployer: state.role === 'employer',
        isAdmin: state.role === 'admin',
        user: { role: state.role },
    }),
}))

const { api } = await import('../api')
const { default: JobDetailPage } = await import('./JobDetailPage')
const { default: JobScreeningPage } = await import('./JobScreeningPage')
const { ExplanationDialog } = await import('../screeningUi/Explanation')
const { resetScreeningStatus } = await import('../screening')

globalThis.IS_REACT_ACT_ENVIRONMENT = true

let root
let host
afterEach(() => {
    act(() => root?.unmount())
    host?.remove()
    root = host = null
    resetScreeningStatus()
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

const button = (el, text) => [...el.querySelectorAll('button')].find((b) => b.textContent.trim() === text)
const click = (node) => act(async () => node.click())
const choose = (select, value) =>
    act(async () => {
        select.value = value
        select.dispatchEvent(new Event('change', { bubbles: true }))
    })
const calls = (method, path) => api.mock.calls.filter(([p, o]) => p === path && (o?.method || 'GET') === method)

const JOB = {
    id: 'j1',
    title: 'Backend developer',
    company: { name: 'Acme' },
    location: 'San Jose',
    employment_type: 'full_time',
    work_mode: 'hybrid',
    openings: 1,
    status: 'open',
    skills: [],
    description: 'Build services.',
    published_at: null,
}

describe('Applying', () => {
    it('shows the notice first and posts only after it is accepted', async () => {
        state.role = 'candidate'
        state.routes = { 'GET /jobs/j1': JOB, 'POST /jobs/j1/applications': { id: 'a1', screening_status: 'pending' } }
        const el = await mount(<JobDetailPage id="j1" />)
        await click(button(el, 'Apply with my resume'))
        expect(el.querySelector('[role="dialog"]').textContent).toContain('Nobody is turned down automatically')
        expect(calls('POST', '/jobs/j1/applications')).toHaveLength(0)
        await click(button(el, 'I understand, apply'))
        expect(calls('POST', '/jobs/j1/applications')).toEqual([
            ['/jobs/j1/applications', { method: 'POST', body: { notice_accepted: true } }],
        ])
        expect(el.textContent).toContain('Applied')
    })
})

describe('Requirements review', () => {
    it('saves kept rows with their weights and a picked match', async () => {
        state.role = 'employer'
        state.routes = {
            'GET /jobs/j1': JOB,
            'GET /jobs/j1/applications': { items: [] },
            'GET /jobs/j1/requirements': {
                status: 'proposed',
                revision: 2,
                proposed: [
                    { esco_uri: 'a', label: 'Python', weight: 1, source: 'description', span: 'Python', sentence: 'You know Python.' },
                    { esco_uri: 'b', label: 'SQL', weight: 1, source: 'description' },
                    { esco_uri: 'c', label: 'Docker', weight: 0.5, source: 'description' },
                ],
                needs_match: [
                    {
                        name: 'Zorblax',
                        required: false,
                        candidates: [
                            { esco_uri: 'z1', label: 'Zorb one', similarity: 0.6 },
                            { esco_uri: 'z2', label: 'Zorb two', similarity: 0.5 },
                        ],
                    },
                ],
                frozen: null,
            },
            'PUT /jobs/j1/requirements': {},
        }
        const el = await mount(<JobScreeningPage id="j1" />)
        await click(button(el, 'Requirements'))
        expect(el.textContent).toContain('We could not place “Zorblax”')
        await click(el.querySelector('input[aria-label="Keep SQL"]'))
        await choose(el.querySelector('select[aria-label="How much Python matters"]'), '0.5')
        await choose(el.querySelector('select[aria-label="Skill for Zorblax"]'), 'z2')
        await choose(el.querySelector('select[aria-label="How much Zorblax matters"]'), '1')
        await click(button(el, 'Save 3 requirements'))
        expect(el.querySelector('[role="dialog"]').textContent).toContain('open applications are checked again')
        expect(calls('PUT', '/jobs/j1/requirements')).toHaveLength(0)
        await click(button(el, 'Save'))
        expect(calls('PUT', '/jobs/j1/requirements')[0][1].body).toEqual({
            requirements: [
                { esco_uri: 'a', weight: 0.5 },
                { esco_uri: 'c', weight: 0.5 },
                { esco_uri: 'z2', weight: 1 },
            ],
        })
    })
})

describe('Applicants', () => {
    it('shows "Applicant" and no resume link outside the access window', async () => {
        state.role = 'employer'
        const row = {
            job_id: 'j1',
            job_title: 'Backend developer',
            applied_at: '2026-11-01T10:00:00Z',
            status: 'new',
            screening_status: 'screened',
            rescreening: false,
            scores: { base: 0.4, with_u: 0.5, with_t: 0.5, final: 0.6 },
            agents_ran: true,
            language_flag: null,
            routes: { linked: 2, missing: 1 },
            requirements: 3,
        }
        state.routes = {
            'GET /jobs/j1': JOB,
            'GET /jobs/j1/requirements': { status: 'frozen', revision: 1, proposed: [], needs_match: [], frozen: null },
            'GET /jobs/j1/applications': { items: [{ ...row, id: 'a1' }] },
        }
        const el = await mount(<JobScreeningPage id="j1" />)
        const card = el.querySelector('li')
        expect(card.querySelector('div > div').textContent).toBe('Applicant')
        expect(card.textContent).toContain('From skills matched directly: 40%')
        expect(card.textContent).toContain('2 in the resume, 1 not shown')
        expect(card.textContent).not.toContain('meets')
        expect(button(card, 'Resume')).toBeUndefined()
    })
})

describe('Explanation', () => {
    it('shows no resume sentence when quotes are no longer shown', async () => {
        state.role = 'employer'
        state.routes = {
            'GET /applications/a1/explanation': {
                application_id: 'a1',
                job_title: 'Backend developer',
                screening_status: 'screened',
                scores: { base: 0.5, final: 0.5 },
                agents_ran: false,
                language_flag: null,
                pipeline_version: 'v1',
                quotes_shown: false,
                requirements: [
                    {
                        esco_uri: 'a',
                        label: 'Python',
                        weight: 1,
                        source: 'description',
                        route: 'linked',
                        credit: 1,
                        evidence: { span: 'Python', sentence: 'Built APIs in Python.' },
                    },
                    { esco_uri: 'b', label: 'SQL', weight: 1, source: 'employer', route: 'missing', credit: 0, evidence: null },
                ],
            },
        }
        const el = await mount(<ExplanationDialog applicationId="a1" onClose={() => {}} />)
        expect(el.textContent).toContain('Resume details are no longer shown for this application')
        expect(el.textContent).not.toContain('Built APIs')
        expect(el.querySelector('mark')).toBeNull()
        expect(el.textContent).toContain('Added by the employer')
    })
})

describe('Profile suggestion', () => {
    it('asks for the suggestion only once the resume has been read', async () => {
        state.role = 'candidate'
        const { default: ProfileSuggestion } = await import('../screeningUi/ProfileSuggestion')
        state.routes = {
            'GET /me/profile-suggestion': {
                state: 'ready',
                resume_id: 'cv1',
                suggestion: { personal: { fullName: 'Sam Lee', email: 's@example.com' }, academic: [], career: {} },
            },
        }
        const holder = document.createElement('div')
        document.body.appendChild(holder)
        const root = createRoot(holder)
        await act(async () => root.render(<ProfileSuggestion ready={false} />))
        expect(calls('GET', '/me/profile-suggestion')).toHaveLength(0)
        await act(async () => root.render(<ProfileSuggestion ready />))
        expect(calls('GET', '/me/profile-suggestion')).toHaveLength(1)
        expect(holder.textContent).toContain('Sam Lee')
        await act(async () => root.unmount())
        holder.remove()
    })

    it('merges the ticked fields into the saved profile, with the chosen school status', async () => {
        state.role = 'candidate'
        const { default: ProfileSuggestion } = await import('../screeningUi/ProfileSuggestion')
        const edu = { institution: 'SJSU', program: 'MS AI', recordId: 'r1', verified: false }
        state.routes = {
            'GET /me/profile-suggestion': {
                state: 'ready',
                resume_id: 'cv1',
                suggestion: {
                    personal: { fullName: 'Sam Lee', phone: '555', email: 'sam@example.com' },
                    academic: [edu],
                    career: { headline: 'Engineer', experience: [{ company: 'Acme', title: 'Intern' }] },
                },
            },
            'GET /profiles/me': {
                id: 'p1',
                personal: { fullName: 'Sam', email: 'sam@example.com' },
                academic: [],
                career: { skills: ['Python'], experience: [{ company: 'Acme', title: 'Intern' }] },
            },
            'PATCH /profiles/me': {},
        }
        const el = await mount(<ProfileSuggestion ready />)
        await click(el.querySelector('input[type="checkbox"]')) // untick the name
        const boxes = [...el.querySelectorAll('input[type="checkbox"]')]
        await click(boxes[boxes.length - 1]) // tick the school
        expect(button(el, 'Add to my profile').disabled).toBe(true)
        await choose(el.querySelector('select[aria-label^="Status of"]'), 'graduated')
        await click(button(el, 'Add to my profile'))
        expect(calls('PATCH', '/profiles/me')[0][1].body).toEqual({
            personal: { fullName: 'Sam', email: 'sam@example.com', phone: '555' },
            academic: [{ ...edu, status: 'graduated' }],
            career: { skills: ['Python'], headline: 'Engineer', experience: [{ company: 'Acme', title: 'Intern' }] },
        })
    })
})
