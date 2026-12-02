import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { JobMatchesDialog } from './EmployerMatchesDialog'

const mocks = vi.hoisted(() => ({ api: vi.fn() }))
vi.mock('../api', () => ({ api: (...a) => mocks.api(...a) }))

let container
let root

beforeEach(() => {
    globalThis.IS_REACT_ACT_ENVIRONMENT = true
    vi.useFakeTimers()
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
})

afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.useRealTimers()
    vi.clearAllMocks()
})

it('triggers employer job matching, displays ranked public candidates, and loads public profile evidence', async () => {
    const model = { name: 'minilm_cosine_v1', score_type: 'cosine_similarity', revision: 'rev' }
    let done = false
    mocks.api.mockImplementation((path, options) => {
        if (path === '/jobs/j1/matches' && !done) {
            return Promise.resolve({ run_id: null, status: 'not_run', model: null, job_id: 'j1', items: [], total: 0 })
        }
        if (path === '/jobs/j1/matching-runs' && options?.method === 'POST') {
            return Promise.resolve({ run_id: 'jr1', status: 'requested', model, job_id: 'j1' })
        }
        if (path === '/jobs/j1/matching-runs/jr1') {
            done = true
            return Promise.resolve({ run_id: 'jr1', status: 'done', model, job_id: 'j1' })
        }
        if (path === '/jobs/j1/matches' && done) {
            return Promise.resolve({
                run_id: 'jr1',
                status: 'done',
                model,
                job_id: 'j1',
                items: [
                    {
                        candidate: { id: 'c1', full_name: 'Alice Public', headline: 'Python Dev', skills: ['Python'] },
                        score: 0.8123,
                        rank: 1,
                        evidence_status: 'ready',
                    },
                ],
                total: 1,
            })
        }
        if (path === '/jobs/j1/matches/explanation') {
            return Promise.resolve({
                run_id: 'jr1',
                candidate_id: 'c1',
                job_id: 'j1',
                model,
                explanation_status: 'ready',
                evidence_kind: 'document_evidence',
                attribution_method: 'not_computed',
                matched_skills: ['Python'],
                not_evidenced_skills: [],
                evidence: [{ requirement: 'Python', source_kind: 'profile', quote: 'Python' }],
                graph_paths: [],
            })
        }
        throw Error(path)
    })

    await act(async () => root.render(<JobMatchesDialog job={{ id: 'j1', title: 'Python Engineer' }} onClose={() => {}} />))
    expect(container.textContent).toContain('public profiles')
    const matchBtn = [...container.querySelectorAll('button')].find((b) => b.textContent.includes('Match candidates'))
    await act(async () => matchBtn.click())
    await act(async () => vi.advanceTimersByTimeAsync(10))
    expect(container.textContent).toContain('Alice Public')
    expect(container.textContent).toContain('Score 0.8123')

    const fitBtn = [...container.querySelectorAll('button')].find((b) => b.textContent.includes('View fit'))
    await act(async () => fitBtn.click())
    expect(container.textContent).toContain('Public profile evidence')
    expect(container.textContent).toContain('(profile): Python')
})
