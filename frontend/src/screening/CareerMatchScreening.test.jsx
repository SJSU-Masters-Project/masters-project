import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, expect, it, vi } from 'vitest'
import CareerMatchPage from '../pages/CareerMatchPage'
const mock = vi.hoisted(() => ({ api: vi.fn() }))
vi.mock('../api', () => ({ api: mock.api }))
vi.mock('../session', () => ({
    useSession: () => ({ user: { id: 'candidate-1', email: 'test@example.com' }, isLoggedIn: true, isCandidate: true }),
}))
let root, container
afterEach(() => {
    if (root) act(() => root.unmount())
    container?.remove()
    vi.useRealTimers()
})
it('opens screening for the selected View fit job without changing match ranking', async () => {
    vi.useFakeTimers()
    globalThis.IS_REACT_ACT_ENVIRONMENT = true
    mock.api.mockReset()
    mock.api.mockImplementation((path, options) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches')
            return Promise.resolve({
                run_id: 'matching-run',
                status: 'done',
                model: { name: 'minilm_cosine_v1', score_type: 'cosine_similarity' },
                total: 2,
                items: [
                    { job: { id: 'job-1', title: 'First job' }, rank: 1, score: 0.1 },
                    { job: { id: 'job-2', title: 'Second job' }, rank: 2, score: 0.2 },
                ],
            })
        if (path === '/me/matching-runs/matching-run') return Promise.resolve({ status: 'done' })
        if (path === '/matches/explanation') return Promise.reject({ message: 'No matching explanation' })
        if (path === '/me/screening-capabilities') return Promise.resolve({ worker_status: 'partial', stages: {} })
        if (path === '/me/screening-runs' && options?.method !== 'POST') return Promise.resolve(null)
        if (path === '/me/screening-runs')
            return Promise.resolve({
                run_id: 'screening-run',
                candidate_id: 'candidate-1',
                job_id: 'job-2',
                status: 'requested',
                execution_mode: 'live',
            })
        if (path === '/me/screening-runs/screening-run')
            return Promise.resolve({
                run_id: 'screening-run',
                candidate_id: 'candidate-1',
                job_id: 'job-2',
                status: 'requested',
                execution_mode: 'live',
                result: null,
            })
        throw Error(path)
    })
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
    await act(async () => root.render(<CareerMatchPage />))
    expect(container.textContent.indexOf('First job')).toBeLessThan(container.textContent.indexOf('Second job'))
    const fitButtons = [...container.querySelectorAll('button')].filter((b) => b.textContent.includes('View fit'))
    await act(async () => fitButtons[1].click())
    expect(container.textContent).toContain('No matching explanation')
    expect(container.textContent).toContain('Some screening stages are unavailable.')
    const screen = [...container.querySelectorAll('button')].find((b) => b.textContent.includes('Run screening'))
    await act(async () => screen.click())
    expect(mock.api).toHaveBeenCalledWith('/me/screening-runs', { method: 'POST', body: { job_id: 'job-2' } })
    expect(container.textContent).toContain('minilm_cosine_v1')
})
