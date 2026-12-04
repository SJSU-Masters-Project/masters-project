import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import CareerMatchPage, { formatScore } from './CareerMatchPage'

const mocks = vi.hoisted(() => ({
    api: vi.fn(),
    session: { user: { id: 'candidate-1', email: 'test@example.com', role: 'candidate' }, isLoggedIn: true, isCandidate: true },
}))
vi.mock('../api', () => ({ api: mocks.api }))
vi.mock('../session', () => ({ useSession: () => mocks.session }))

const model = { name: 'minilm_cosine_v1', score_type: 'cosine_similarity', revision: 'rev' }
const match = (id, rank, score = 0.4) => ({
    job: { id, title: `Role ${id}`, company: { name: 'Example' } },
    rank,
    score,
    evidence_status: 'ready',
})
const results = (items, extra = {}) => ({
    status: 'done',
    run_id: 'run-1',
    model,
    items,
    total: items.length,
    limit: 20,
    offset: 0,
    ...extra,
})
const explanation = (job, quote) => ({
    run_id: 'run-1',
    candidate_id: 'candidate-1',
    job_id: job,
    model,
    explanation_status: 'ready',
    evidence_kind: 'document_evidence',
    attribution_method: 'not_computed',
    matched_skills: ['Python'],
    not_evidenced_skills: ['SQL'],
    evidence: [{ source_id: 's', source_kind: 'resume', requirement: 'Python', quote, start: 0 }],
    graph_paths: [],
})
const deferred = () => {
    let resolve
    const promise = new Promise((r) => {
        resolve = r
    })
    return { promise, resolve }
}
let container, root
const flush = async () => {
    await act(async () => {
        await Promise.resolve()
        await Promise.resolve()
        await Promise.resolve()
    })
}
const click = async (text) => {
    const button = [...container.querySelectorAll('button')].find((el) => el.textContent.includes(text))
    expect(button).toBeTruthy()
    await act(async () => button.click())
    await flush()
}

beforeEach(() => {
    vi.useFakeTimers()
    globalThis.IS_REACT_ACT_ENVIRONMENT = true
    mocks.api.mockReset()
    mocks.session = { user: { id: 'candidate-1', email: 'test@example.com', role: 'candidate' }, isLoggedIn: true, isCandidate: true }
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
    localStorage.clear()
})
afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.useRealTimers()
})
const mount = async () => {
    await act(async () => root.render(<CareerMatchPage />))
    await flush()
}

describe('server-driven CareerMatch', () => {
    it('requests a run, polls its lifecycle, and displays server order and raw scores', async () => {
        let runStatus = 'requested'
        mocks.api.mockImplementation((path, options) => {
            if (path === '/profiles/me') return Promise.resolve({ sections: [] })
            if (path === '/me/matching-runs') return Promise.resolve({ run_id: 'run-1', status: 'requested', model })
            if (path === '/me/matching-runs/run-1') return Promise.resolve({ status: runStatus, model })
            if (path === '/me/matches')
                return Promise.resolve(
                    options.params.run_id && runStatus === 'done'
                        ? results([match('b', 3, 0.1), match('a', 8, 0.9)])
                        : { status: options.params.run_id ? runStatus : 'not_run', run_id: options.params.run_id || null, items: [] }
                )
            throw Error(path)
        })
        await mount()
        expect(container.textContent).toContain('No matching run yet')
        await click('Find matches')
        expect(container.textContent).toContain('Matching requested')
        runStatus = 'running'
        await act(async () => vi.advanceTimersByTimeAsync(0))
        expect(container.textContent).toContain('Matching running')
        runStatus = 'done'
        await act(async () => vi.advanceTimersByTimeAsync(5000))
        await flush()
        expect(container.textContent.indexOf('Role b')).toBeLessThan(container.textContent.indexOf('Role a'))
        expect(container.textContent).toContain('Score 0.1000')
        expect(container.textContent).toContain('cosine_similarity')
        expect(container.textContent).not.toContain('10%')
        expect(formatScore(-0.123456)).toBe('-0.1235')
        expect(mocks.api.mock.calls.some(([path, opts]) => path === '/me/matches' && opts.params.run_id === 'run-1')).toBe(true)
    })

    it('does not display old evidence after changing the selected job, and hides stale results', async () => {
        const first = deferred()
        const second = deferred()
        let status = 'done'
        mocks.api.mockImplementation((path, options) => {
            if (path === '/profiles/me') return Promise.resolve({ sections: [] })
            if (path === '/me/matches') return Promise.resolve(results([match('a', 1), match('b', 2)]))
            if (path === '/me/matching-runs/run-1') return Promise.resolve({ status, model })
            if (path === '/matches/explanation') return options.params.job_id === 'a' ? first.promise : second.promise
            throw Error(path)
        })
        await mount()
        await click('View fit')
        await click('Close')
        const buttons = [...container.querySelectorAll('button')].filter((b) => b.textContent.includes('View fit'))
        await act(async () => buttons[1].click())
        await flush()
        await act(async () => first.resolve(explanation('a', 'old quote')))
        expect(container.textContent).not.toContain('old quote')
        await act(async () => second.resolve(explanation('b', 'exact quote')))
        expect(container.textContent).toContain('exact quote')
        expect(container.textContent).toContain('not computed')
        const calls = mocks.api.mock.calls.filter(([path]) => path === '/matches/explanation')
        expect(calls[1][1].params).toEqual({ run_id: 'run-1', candidate_id: 'candidate-1', job_id: 'b' })
        status = 'stale'
        await act(async () => vi.advanceTimersByTimeAsync(5000))
        expect(container.textContent).not.toContain('exact quote')
        expect(container.textContent).not.toContain('Role b')
        expect(container.textContent).toContain('Recompute matches')
    })

    it('handles failed runs, unavailable requests, and wrong roles without fabricated matches', async () => {
        mocks.api.mockImplementation((path) => {
            if (path === '/profiles/me') return Promise.resolve({ sections: [] })
            if (path === '/me/matches') return Promise.resolve({ run_id: 'run-1', status: 'failed', model, items: [] })
            if (path === '/me/matching-runs/run-1')
                return Promise.resolve({ status: 'failed', model, error: { message: 'Inference failed' } })
            if (path === '/me/matching-runs') return Promise.reject({ status: 403, message: 'Candidate role required' })
            throw Error(path)
        })
        await mount()
        await act(async () => vi.advanceTimersByTimeAsync(5000))
        expect(container.textContent).toContain('Inference failed')
        await click('Recompute matches')
        expect(container.textContent).toContain('Candidate role required')
        mocks.session = { user: { id: 'employer', email: 'e@example.com' }, isLoggedIn: true, isCandidate: false }
        await act(async () => root.render(<CareerMatchPage />))
        expect(container.textContent).toContain('available to student and candidate accounts')
    })

    it('sends filters and pagination to the server without reordering', async () => {
        mocks.api.mockImplementation((path, options) => {
            if (path === '/profiles/me') return Promise.resolve({ sections: [] })
            if (path === '/me/matches')
                return Promise.resolve(
                    results([match(options.params.offset ? 'next' : 'first', options.params.offset ? 21 : 2)], {
                        total: 21,
                        offset: options.params.offset,
                    })
                )
            if (path === '/me/matching-runs/run-1') return Promise.resolve({ status: 'done', model })
            throw Error(path)
        })
        await mount()
        await click('Next')
        expect(container.textContent).toContain('Role next')
        const select = container.querySelector('select[aria-label="Work mode"]')
        await act(async () => {
            select.value = 'remote'
            select.dispatchEvent(new Event('change', { bubbles: true }))
        })
        await flush()
        const last = mocks.api.mock.calls.filter(([path]) => path === '/me/matches').at(-1)[1].params
        expect(last.work_mode).toBe('remote')
        expect(last.offset).toBe(0)
        expect(last.limit).toBe(20)
    })
})

it('resumes an existing in-flight run and never overlaps status polls', async () => {
    const firstPoll = deferred()
    let polls = 0
    mocks.api.mockImplementation((path, options) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matching-runs') return Promise.reject({ code: 'matching_run_in_progress', details: { run_id: 'run-1' } })
        if (path === '/me/matching-runs/run-1') {
            polls += 1
            return firstPoll.promise
        }
        if (path === '/me/matches')
            return Promise.resolve({
                run_id: options.params.run_id || null,
                status: options.params.run_id ? 'running' : 'not_run',
                model,
                items: [],
            })
        throw Error(path)
    })
    await mount()
    await click('Find matches')
    await act(async () => vi.advanceTimersByTimeAsync(15000))
    expect(polls).toBe(1)
    expect(container.textContent).toContain('Matching running')
    await act(async () => firstPoll.resolve({ status: 'failed', error: { message: 'Worker unavailable' }, model }))
    expect(container.textContent).toContain('Worker unavailable')
})

it('shows explanation unavailable without inventing evidence, and handles authentication errors', async () => {
    mocks.api.mockImplementation((path) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches') return Promise.resolve(results([match('a', 1)]))
        if (path === '/me/matching-runs/run-1') return Promise.resolve({ status: 'done', model })
        if (path === '/matches/explanation') return Promise.reject({ status: 404, message: 'Explanation unavailable' })
        throw Error(path)
    })
    await mount()
    await click('View fit')
    expect(container.textContent).toContain('Explanation unavailable')
    expect(container.textContent).not.toContain('Requirements evidenced')
    mocks.session = { user: null, isLoggedIn: false, isCandidate: false }
    await act(async () => root.render(<CareerMatchPage />))
    expect(container.textContent).toContain('Please log in')
    expect(container.textContent).not.toContain('Role a')
})

it('rejects a delayed result page after the run becomes stale', async () => {
    const slowPage = deferred()
    let listCalls = 0
    let status = 'done'
    mocks.api.mockImplementation((path) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches') {
            listCalls += 1
            return listCalls >= 3 ? slowPage.promise : Promise.resolve(results([match('old', 1)]))
        }
        if (path === '/me/matching-runs/run-1') return Promise.resolve({ status, model })
        throw Error(path)
    })
    await mount()
    await act(async () => vi.advanceTimersByTimeAsync(5000))
    expect(listCalls).toBeGreaterThanOrEqual(3)
    status = 'stale'
    await act(async () => vi.advanceTimersByTimeAsync(5000))
    expect(container.textContent).toContain('Recompute matches to see current results')
    await act(async () => slowPage.resolve(results([match('old', 1)])))
    expect(container.textContent).not.toContain('Role old')
})

it('renders experimental model provenance, graph paths, unavailable explanation, and explanation stale errors', async () => {
    const expModel = { name: 'gnn_residual_v1', score_type: 'gnn_residual_logit', revision: 'r1', experimental: true }
    let explainMode = 'graph'
    mocks.api.mockImplementation((path) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches') return Promise.resolve(results([match('a', 1, 1.25)], { model: expModel }))
        if (path === '/me/matching-runs/run-1') return Promise.resolve({ status: 'done', model: expModel })
        if (path === '/matches/explanation') {
            if (explainMode === 'graph') {
                return Promise.resolve({
                    run_id: 'run-1',
                    candidate_id: 'candidate-1',
                    job_id: 'a',
                    model: expModel,
                    explanation_status: 'unavailable',
                    evidence_kind: 'graph_attribution',
                    attribution_method: 'gnnexplainer',
                    matched_skills: [],
                    not_evidenced_skills: ['Kubernetes'],
                    evidence: [],
                    graph_paths: [['candidate-1', 'Python', 'a']],
                })
            }
            return Promise.reject({ code: 'matching_result_stale', message: 'Stale' })
        }
        throw Error(path)
    })
    await mount()
    expect(container.textContent).toContain('Experimental')
    expect(container.textContent).toContain('Score 1.2500')
    await click('View fit')
    expect(container.textContent).toContain('GNNExplainer (experimental)')
    expect(container.textContent).toContain('Supplied graph paths')
    expect(container.textContent).toContain('Paths are not proof of causal score attribution.')
    expect(container.textContent).not.toContain('Source evidence')

    explainMode = 'stale'
    await click('Close')
    await click('View fit')
    expect(container.textContent).toContain('Recompute matches to see current results')
    expect(container.textContent).not.toContain('Role a')
})

it('shows an explanatory outage message when the API is unreachable', async () => {
    mocks.api.mockImplementation((path) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches') return Promise.reject(new TypeError('Failed to fetch'))
        throw Error(path)
    })
    await mount()
    expect(container.textContent).toContain('unavailable')
    expect(container.textContent).toContain('The matching service is currently unreachable.')
})

it('supports opt-in experimental GNN selection, structured graph paths, and honest model_unavailable errors', async () => {
    const expModel = { name: 'gnn_residual_v1', score_type: 'gnn_residual_logit', revision: 'r1', experimental: true }
    const posted = []
    let failModel = false
    mocks.api.mockImplementation((path, options) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches' && !options?.params?.run_id)
            return Promise.resolve({ run_id: null, status: 'not_run', model: null, items: [], total: 0 })
        if (path === '/me/matching-runs' && options?.method === 'POST') {
            posted.push(options.body)
            if (failModel) return Promise.reject({ status: 400, code: 'model_unavailable', message: 'Requested model is not enabled.' })
            return Promise.resolve({ run_id: 'gnn-run-1', status: 'requested', model: expModel })
        }
        if (path === '/me/matching-runs/gnn-run-1') return Promise.resolve({ status: 'done', model: expModel })
        if (path === '/me/matches' && options?.params?.run_id === 'gnn-run-1') {
            return Promise.resolve(results([match('g1', 1, 0.7123)], { run_id: 'gnn-run-1', model: expModel }))
        }
        if (path === '/matches/explanation') {
            return Promise.resolve({
                run_id: 'gnn-run-1',
                candidate_id: 'candidate-1',
                job_id: 'g1',
                model: expModel,
                explanation_status: 'ready',
                evidence_kind: 'graph_attribution',
                attribution_method: 'gnnexplainer',
                matched_skills: ['Python'],
                not_evidenced_skills: [],
                evidence: [],
                graph_paths: [
                    {
                        kind: 'candidate',
                        skill: 'Python',
                        esco_uri: 'http://data.europa.eu/esco/skill/py',
                        mask_mean_forward_reverse: 0.5123,
                        experimental: true,
                        deletion_probe: { full_score: 0.7123, deleted_top_k_score: 0.7011, signed_score_drop: 0.0112 },
                        source_mentions: [{ source_kind: 'resume', quote: 'Python' }],
                    },
                ],
            })
        }
        throw Error(path)
    })
    await act(async () => root.render(<CareerMatchPage experimentalGnnEnabled />))
    const modelSelect = container.querySelector('select[aria-label="Scoring model"]')
    expect(modelSelect).toBeTruthy()
    await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(modelSelect, 'gnn_residual_v1')
        modelSelect.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await click('Find matches')
    expect(posted).toEqual([{ model: 'gnn_residual_v1' }])
    await act(async () => vi.advanceTimersByTimeAsync(1))
    expect(container.textContent).toContain('Role g1')
    await click('View fit')
    expect(container.textContent).toContain('Mask weight: 0.5123')
    expect(container.textContent).toContain('Deletion score delta: 0.0112')
    expect(container.textContent).toContain('resume: Python')

    failModel = true
    await click('Close')
    await click('Recompute matches')
    expect(container.textContent).toContain('Requested model is not enabled.')
    expect(container.textContent).not.toContain('Role g1')
})

it('toggles saved jobs and filters the Saved jobs tab without losing candidate isolation', async () => {
    mocks.api.mockImplementation((path) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matches') return Promise.resolve(results([match('a', 1), match('b', 2)]))
        if (path === '/me/matching-runs/run-1') return Promise.resolve({ status: 'done', model })
        throw Error(path)
    })
    await mount()
    const saveBtn = container.querySelector('button[aria-pressed="false"]')
    expect(saveBtn).toBeTruthy()
    await act(async () => saveBtn.click())
    await click('Saved jobs')
    expect(container.textContent).toContain('Role a')
    expect(container.textContent).not.toContain('Role b')
})

it('supports opt-in ModernBERT listwise calibrated model selection', async () => {
    const mbModel = {
        name: 'modernbert_listwise_v1',
        score_type: 'calibrated_probability',
        checkpoint: 'answerdotai/ModernBERT-base (listwise-distilled)',
        revision: '76ac9c4b',
    }
    const posted = []
    let runRequested = false
    mocks.api.mockImplementation((path, options) => {
        if (path === '/profiles/me') return Promise.resolve({ sections: [] })
        if (path === '/me/matching-runs' && options?.method === 'POST') {
            posted.push(options.body)
            runRequested = true
            return Promise.resolve({ run_id: 'mb-run-1', status: 'requested', model: mbModel })
        }
        if (path === '/me/matching-runs/mb-run-1') return Promise.resolve({ status: 'done', model: mbModel })
        if (path === '/me/matches') {
            if (!runRequested) return Promise.resolve({ run_id: null, status: 'not_run', model: null, items: [], total: 0 })
            return Promise.resolve(results([match('m1', 1, 0.8123)], { run_id: 'mb-run-1', model: mbModel }))
        }
        throw Error(path)
    })
    await act(async () => root.render(<CareerMatchPage modernbertEnabled />))
    const modelSelect = container.querySelector('select[aria-label="Scoring model"]')
    expect(modelSelect).toBeTruthy()
    await act(async () => {
        Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(modelSelect, 'modernbert_listwise_v1')
        modelSelect.dispatchEvent(new Event('change', { bubbles: true }))
    })
    await click('Find matches')
    expect(posted).toEqual([{ model: 'modernbert_listwise_v1' }])
    await act(async () => vi.advanceTimersByTimeAsync(1))
    expect(container.textContent).toContain('modernbert_listwise_v1')
    expect(container.textContent).toContain('calibrated_probability')
    expect(container.textContent).toContain('0.8123')
})
