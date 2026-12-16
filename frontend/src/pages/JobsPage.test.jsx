import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'

const state = { jobs: null, external: null, jobsError: null, externalError: null, externalGate: null }

vi.mock('../api', () => ({
    api: vi.fn(async (path) => {
        if (path === '/jobs') {
            if (state.jobsError) throw new Error(state.jobsError)
            return state.jobs
        }
        if (path === '/external-jobs') {
            if (state.externalError) throw Object.assign(new Error('Resource not found.'), { status: 404 })
            // Capture the answer when the request is made; a gate holds it back.
            const res = typeof state.external === 'function' ? state.external() : state.external
            const gate = state.externalGate
            if (gate) await gate
            return res
        }
        throw new Error(`unexpected ${path}`)
    }),
}))

const { api } = await import('../api')
const { default: JobsPage } = await import('./JobsPage')

globalThis.IS_REACT_ACT_ENVIRONMENT = true

const page = (items) => ({ items, total: items.length, limit: 12, offset: 0 })
const JOB = {
    id: 'j1',
    company: { id: 'c1', name: 'Acme' },
    title: 'Data Analyst',
    location: 'San Jose, CA',
    work_mode: 'hybrid',
    employment_type: 'full_time',
    skills: [{ name: 'SQL', required: true }],
    openings: 1,
}
const EXTERNAL = {
    id: 'e1',
    source: 'greenhouse',
    company_name: 'Stripe',
    title: 'Software Engineer, New Grad',
    location: 'Chicago, IL',
    work_mode: null,
    employment_type: 'internship',
    apply_url: 'https://stripe.com/jobs/search?gh_jid=101',
    posted_at: '2026-12-01T00:00:00.000Z',
    last_seen_at: '2026-12-15T00:00:00.000Z',
}

let root
let host
afterEach(() => {
    act(() => root?.unmount())
    host?.remove()
    root = host = null
    Object.assign(state, { jobs: null, external: null, jobsError: null, externalError: null, externalGate: null })
    api.mockClear()
})

async function mount() {
    host = document.createElement('div')
    document.body.append(host)
    root = createRoot(host)
    await act(async () => root.render(<JobsPage />))
    await act(async () => {})
    return host
}

describe('JobsPage', () => {
    it('shows employer jobs and outside listings as separate, labelled sections', async () => {
        state.jobs = page([JOB])
        state.external = page([EXTERNAL])
        const el = await mount()

        expect(el.textContent).toContain('Jobs on myAcademic Careers')
        expect(el.textContent).toContain('More jobs from company career sites')

        const internal = [...el.querySelectorAll('a')].find((a) => a.textContent.includes('Data Analyst'))
        expect(internal.getAttribute('href')).toBe('/jobs/j1')
        expect(internal.getAttribute('target')).toBeNull()
        expect(internal.textContent).toContain('Apply here')

        const outside = [...el.querySelectorAll('a')].find((a) => a.textContent.includes('New Grad'))
        expect(outside.getAttribute('href')).toBe(EXTERNAL.apply_url)
        expect(outside.getAttribute('target')).toBe('_blank')
        expect(outside.getAttribute('rel')).toBe('noopener noreferrer')
        expect(outside.textContent).toContain('Company site')
        expect(outside.textContent).toContain('Internship')
    })

    it('shows no empty pill when a listing has no work mode', async () => {
        state.jobs = page([])
        state.external = page([EXTERNAL])
        const el = await mount()
        const outside = [...el.querySelectorAll('a')].find((a) => a.textContent.includes('New Grad'))
        const pills = [...outside.querySelectorAll('span')].filter((s) => s.className.includes('pill'))
        expect(pills.every((p) => p.textContent.trim().length > 0)).toBe(true)
    })

    it('explains an empty employer list when outside listings exist', async () => {
        state.jobs = page([])
        state.external = page([EXTERNAL])
        const el = await mount()
        expect(el.textContent).toContain('No employers have posted jobs here yet')
        expect(el.textContent).not.toContain('No open jobs yet')
    })

    it('keeps the original empty state when both lists are empty', async () => {
        state.jobs = page([])
        state.external = page([])
        const el = await mount()
        expect(el.textContent).toContain('No open jobs yet. Check back soon.')
        expect(el.textContent).not.toContain('More jobs from company career sites')
    })

    it('hides the outside section when its request fails', async () => {
        state.jobs = page([JOB])
        state.externalError = true
        const el = await mount()
        expect(el.textContent).toContain('Data Analyst')
        expect(el.textContent).not.toContain('More jobs from company career sites')
        expect(el.textContent).not.toContain('Jobs on myAcademic Careers')
    })

    it('keeps outside listings when the employer list fails', async () => {
        state.jobsError = 'Unable to load jobs.'
        state.external = page([EXTERNAL])
        const el = await mount()
        expect(el.querySelector('[role="alert"]').textContent).toContain('Unable to load jobs.')
        expect(el.textContent).toContain('New Grad')
    })

    it('sends the same filters to both lists and resets both pages on a filter change', async () => {
        state.jobs = { items: [JOB], total: 30, limit: 12, offset: 0 }
        state.external = { items: [EXTERNAL], total: 30, limit: 12, offset: 0 }
        const el = await mount()

        const next = [...el.querySelectorAll('button')].filter((b) => b.textContent === 'Next')
        expect(next).toHaveLength(2)
        await act(async () => next[1].click())
        await act(async () => {})
        const lastExt = api.mock.calls.filter(([p]) => p === '/external-jobs').at(-1)[1].params
        expect(lastExt.offset).toBe(12)

        const select = el.querySelector('select[aria-label="Employment type"]')
        await act(async () => {
            select.value = 'internship'
            select.dispatchEvent(new Event('change', { bubbles: true }))
        })
        await act(async () => {})
        const jobsParams = api.mock.calls.filter(([p]) => p === '/jobs').at(-1)[1].params
        const extParams = api.mock.calls.filter(([p]) => p === '/external-jobs').at(-1)[1].params
        expect(jobsParams).toMatchObject({ employment_type: 'internship', offset: 0 })
        expect(extParams).toMatchObject({ employment_type: 'internship', offset: 0 })
    })

    it('ignores a slow answer for filters that are no longer selected', async () => {
        state.jobs = page([JOB])
        state.external = page([EXTERNAL])
        const el = await mount()

        // The answer for "Remote" is held back until after the answer for "Internship".
        let release
        state.externalGate = new Promise((r) => (release = r))
        state.external = () => page([{ ...EXTERNAL, id: 'old', title: 'Stale remote role' }])
        const mode = el.querySelector('select[aria-label="Work mode"]')
        await act(async () => {
            mode.value = 'remote'
            mode.dispatchEvent(new Event('change', { bubbles: true }))
        })
        state.externalGate = null
        state.external = page([{ ...EXTERNAL, id: 'new', title: 'Current internship' }])
        const type = el.querySelector('select[aria-label="Employment type"]')
        await act(async () => {
            type.value = 'internship'
            type.dispatchEvent(new Event('change', { bubbles: true }))
        })
        await act(async () => {})
        await act(async () => release())
        await act(async () => {})

        expect(el.textContent).toContain('Current internship')
        expect(el.textContent).not.toContain('Stale remote role')
    })
})
