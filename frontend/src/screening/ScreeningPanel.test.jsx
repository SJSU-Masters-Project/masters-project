import React, { act } from 'react'
import { createRoot } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ScreeningPanel from './ScreeningPanel'

const mock = vi.hoisted(() => ({ api: vi.fn(), latest: vi.fn() }))
vi.mock('../api', () => ({
    api: (path, options) =>
        path === '/me/screening-runs' && options?.method !== 'POST' ? mock.latest(options.params.job_id) : mock.api(path, options),
}))
const capabilities = {
    worker_status: 'partial',
    stages: { B: { status: 'ready' }, U: { status: 'unavailable', reason: 'Resolver unavailable' }, T: { status: 'ready' } },
}
const source = (quote) => ({ source_kind: 'resume', source_id: 'resume-1', text_sha256: 'hash', quote, start: 0, end: quote.length })
// Synthetic UI fixture: values are not model results or qualifications.
const result = {
    execution_mode: 'live',
    method: 'weighted_requirement_coverage',
    threshold: 0.25,
    configurations: {
        B: { status: 'ready', score: 0.25, advances: true },
        BU: { status: 'unavailable', score: null, advances: null },
        BT: { status: 'unscorable', score: null, advances: null },
        BTU: { status: 'ready', score: 0.5, advances: true },
    },
    stages: {
        B: { status: 'ready' },
        U: { status: 'unavailable', reason: 'Resolver unavailable' },
        T_base: { status: 'not_needed' },
        T_both: { status: 'ready' },
    },
    requirements: [{ uri: 'skill:python', label: 'Python', weight: 1, source_mentions: [] }],
    contributions: [{ requirement_uri: 'skill:python', requirement_weight: 1, credits: { B: 1, BU: null, BT: null, BTU: 1 } }],
    evidence: [
        { evidence_id: '1', origin: 'B', status: 'accepted', uri: 'skill:python', credit: 1, source: source('direct quote') },
        { evidence_id: '2', origin: 'U', status: 'accepted', uri: 'skill:python', credit: 1, source: source('resolved quote') },
        { evidence_id: '3', origin: 'T_base', status: 'accepted', uri: 'skill:python', credit: 0.5, source: source('inferred quote') },
        {
            evidence_id: '4',
            origin: 'T_both',
            status: 'rejected_quote',
            uri: 'skill:python',
            credit: 0,
            source: source('unverified forbidden text'),
        },
    ],
    limitations: ['Model inference is experimental.'],
}
const run = (status, overrides = {}) => ({
    run_id: 'run-1',
    candidate_id: 'candidate-1',
    job_id: 'job-1',
    execution_mode: 'live',
    status,
    result: null,
    ...overrides,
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
const click = async (label) => {
    const b = [...container.querySelectorAll('button')].find((el) => el.textContent.includes(label))
    expect(b).toBeTruthy()
    await act(async () => b.click())
    await flush()
}
const mount = async (job = 'job-1') => {
    await act(async () => root.render(<ScreeningPanel jobId={job} candidateId="candidate-1" />))
    await flush()
}

beforeEach(() => {
    vi.useFakeTimers()
    globalThis.IS_REACT_ACT_ENVIRONMENT = true
    mock.api.mockReset()
    mock.latest.mockReset().mockResolvedValue(null)
    container = document.createElement('div')
    document.body.appendChild(container)
    root = createRoot(container)
})
afterEach(() => {
    act(() => root.unmount())
    container.remove()
    vi.useRealTimers()
})

describe('candidate screening (synthetic fixtures)', () => {
    it('keeps a saved score visible when the worker is offline and refreshes availability', async () => {
        let workerStatus = 'unavailable'
        mock.latest.mockResolvedValue(run('done', { result }))
        mock.api.mockImplementation((path) =>
            Promise.resolve(
                path === '/me/screening-capabilities' ? { ...capabilities, worker_status: workerStatus } : run('done', { result })
            )
        )
        await mount()
        expect(container.textContent).toContain('Coverage by configuration')
        expect(container.textContent).toContain('Recorded from a live run.')
        expect(container.textContent).toContain('The screening worker is offline.')
        expect(container.textContent).not.toContain('Run screening again')
        workerStatus = 'ready'
        await click('Check again')
        expect(container.textContent).toContain('Run screening again')
        expect(mock.api.mock.calls.some(([, options]) => options?.method === 'POST')).toBe(false)
    })
    it('shows the requirements that gained credit and keeps unrelated evidence in the collapsed audit', async () => {
        const improved = {
            ...result,
            configurations: {
                B: { status: 'ready', score: 0, advances: false },
                BU: { status: 'ready', score: 0, advances: false },
                BT: { status: 'ready', score: 0, advances: false },
                BTU: { status: 'ready', score: 0.5, advances: true },
            },
            contributions: [{ requirement_uri: 'skill:python', requirement_weight: 1, credits: { B: 0, BU: 0, BT: 0, BTU: 0.5 } }],
            evidence: [
                { ...result.evidence[0], uri: 'skill:unrelated' },
                { ...result.evidence[3] },
                {
                    evidence_id: '5',
                    origin: 'T_both',
                    status: 'accepted',
                    uri: 'skill:python',
                    credit: 0.5,
                    source: source('combined quote'),
                },
            ],
        }
        mock.latest.mockResolvedValue(run('done', { result: improved }))
        mock.api.mockResolvedValue(capabilities)
        await mount()
        const [requirement, audit] = container.querySelectorAll('details')
        expect(requirement.querySelector('summary').textContent).toContain('Python · +0.5 credit · Highest credit with both stages')
        expect(requirement.open).toBe(false)
        requirement.querySelector('summary').click()
        expect(requirement.open).toBe(true)
        expect(requirement.textContent).toContain('combined quote')
        expect(requirement.textContent).toContain('Résumé · character offsets [0, 14)')
        expect(requirement.textContent).not.toContain('direct quote')
        expect(audit.open).toBe(false)
        expect(audit.textContent).toContain('direct quote')
        expect(container.textContent).not.toContain('unverified forbidden text')
    })
    it('restores the latest verified run and shows current worker progress without posting', async () => {
        const progress = { stage: 'U', detail: 'Resolving an unresolved term with the model' }
        mock.latest.mockResolvedValue(run('running', { progress }))
        mock.api.mockImplementation((path) =>
            Promise.resolve(path === '/me/screening-capabilities' ? capabilities : run('done', { result }))
        )
        await mount()
        expect(mock.latest).toHaveBeenCalledWith('job-1')
        expect(container.textContent).toContain('Screening in progress')
        expect(container.textContent).toContain(progress.detail)
        await act(async () => vi.advanceTimersByTimeAsync(0))
        expect(container.textContent).toContain('Coverage by configuration')
        expect(mock.api.mock.calls.some(([, options]) => options?.method === 'POST')).toBe(false)
    })
    it('shows the direct match for a baseline-only run and keeps alias records separate', async () => {
        const baseline = {
            ...result,
            configurations: {
                ...result.configurations,
                B: { status: 'ready', score: 0.5, advances: true },
                BT: { status: 'unavailable', score: null, advances: null },
                BTU: { status: 'unavailable', score: null, advances: null },
            },
            requirements: [...result.requirements, { uri: 'skill:sql', label: 'SQL', weight: 1, source_mentions: [] }],
            contributions: [
                { requirement_uri: 'skill:python', requirement_weight: 1, credits: { B: 1, BU: null, BT: null, BTU: null } },
                { requirement_uri: 'skill:sql', requirement_weight: 1, credits: { B: 0, BU: null, BT: null, BTU: null } },
            ],
            evidence: [result.evidence[0], { ...result.evidence[1], relation: 'alias' }],
        }
        mock.latest.mockResolvedValue(run('partial', { result: baseline }))
        mock.api.mockResolvedValue(capabilities)
        await mount()
        expect(container.textContent).toContain('1 of 2 requirements received direct credit.')
        const [requirement, terms, audit, other] = container.querySelectorAll('details')
        expect(requirement.querySelector('summary').textContent).toContain('Python · 1 direct credit')
        expect(requirement.textContent).toContain('direct quote')
        expect(requirement.textContent).not.toContain('resolved quote')
        expect(terms.querySelector('summary').textContent).toContain('Term explanations (1)')
        expect(terms.textContent).toContain('Recognized alias')
        expect(audit.querySelector('summary').textContent).toContain('Full screening audit')
        expect(other.open).toBe(false)
        expect(other.textContent).toContain('resolved quote')
    })
    it('posts the selected job, polls the requested run, and labels partial results and origins', async () => {
        let status = 'running'
        mock.api.mockImplementation((path) => {
            if (path === '/me/screening-capabilities') return Promise.resolve(capabilities)
            if (path === '/me/screening-runs') return Promise.resolve(run('requested'))
            if (path === '/me/screening-runs/run-1')
                return Promise.resolve(run(status, status === 'partial' ? { result } : { progress: { stage: 'U' } }))
            throw Error(path)
        })
        await mount()
        expect(container.textContent).toContain('Resolver unavailable')
        await click('Run screening')
        expect(mock.api).toHaveBeenCalledWith('/me/screening-runs', { method: 'POST', body: { job_id: 'job-1' } })
        await act(async () => vi.advanceTimersByTimeAsync(0))
        expect(container.textContent).toContain('running')
        status = 'partial'
        await act(async () => vi.advanceTimersByTimeAsync(5000))
        await flush()
        for (const text of [
            'Partial',
            'live',
            '0.25',
            'B+U',
            'unavailable',
            'unscorable',
            'direct quote',
            'resolved quote',
            'inferred quote',
            'Semantic support requires review.',
            'Model inference is experimental.',
        ])
            expect(container.textContent).toContain(text)
        expect(container.textContent).not.toContain('unverified forbidden text')
        expect(container.textContent).not.toContain('25%')
    })

    it('clears a selected pair and ignores a late response when switching jobs', async () => {
        const late = deferred()
        mock.api.mockImplementation((path) =>
            path === '/me/screening-capabilities'
                ? Promise.resolve(capabilities)
                : path === '/me/screening-runs'
                  ? Promise.resolve(run('requested'))
                  : late.promise
        )
        await mount()
        await click('Run screening')
        await act(async () => vi.advanceTimersByTimeAsync(0))
        await mount('job-2')
        await act(async () => late.resolve(run('done', { result })))
        expect(container.textContent).not.toContain('direct quote')
        expect(container.textContent).not.toContain('0.5000')
    })

    it('resumes a duplicate run, clears stale results, and never overlaps polls', async () => {
        const pending = deferred()
        let polls = 0
        mock.api.mockImplementation((path) => {
            if (path === '/me/screening-capabilities') return Promise.resolve(capabilities)
            if (path === '/me/screening-runs')
                return Promise.reject({ status: 409, code: 'screening_run_in_progress', details: { run_id: 'run-1' } })
            polls += 1
            return pending.promise
        })
        await mount()
        await click('Run screening')
        await act(async () => vi.advanceTimersByTimeAsync(15000))
        expect(polls).toBe(1)
        await act(async () => pending.resolve(run('stale')))
        expect(container.textContent).toContain('stale')
        expect(container.textContent).not.toContain('direct quote')
    })

    it('shows unavailable capabilities and failed runs, then allows retry', async () => {
        let attempts = 0
        mock.api.mockImplementation((path) => {
            if (path === '/me/screening-capabilities') return Promise.reject({ message: 'Capabilities unavailable' })
            if (path === '/me/screening-runs') {
                attempts += 1
                return attempts === 1
                    ? Promise.reject({ status: 403, message: 'Candidate access required' })
                    : Promise.resolve(run('requested'))
            }
            return Promise.resolve(run('failed', { error: { message: 'Worker unavailable' } }))
        })
        await mount()
        expect(container.textContent).toContain('Capabilities unavailable')
        await click('Run screening')
        expect(container.textContent).toContain('Candidate access required')
        await click('Retry screening')
        await act(async () => vi.advanceTimersByTimeAsync(0))
        expect(container.textContent).toContain('Worker unavailable')
    })
})

it('hides completed evidence as soon as the server reports stale', async () => {
    let status = 'done'
    mock.api.mockImplementation((path) => {
        if (path === '/me/screening-capabilities') return Promise.resolve(capabilities)
        if (path === '/me/screening-runs') return Promise.resolve(run('requested'))
        return Promise.resolve(run(status, status === 'done' ? { result } : { result }))
    })
    await mount()
    await click('Run screening')
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(container.textContent).toContain('direct quote')
    status = 'stale'
    await act(async () => vi.advanceTimersByTimeAsync(5000))
    expect(container.textContent).toContain('stale')
    expect(container.textContent).not.toContain('direct quote')
})

it('rejects wrong-pair responses and explicitly labels a frozen replay', async () => {
    let wrong = true
    const frozen = { ...result, execution_mode: 'frozen' }
    mock.api.mockImplementation((path) => {
        if (path === '/me/screening-capabilities') return Promise.resolve(capabilities)
        if (path === '/me/screening-runs') return Promise.resolve(run('requested'))
        return Promise.resolve(wrong ? run('done', { job_id: 'other', result }) : run('done', { execution_mode: 'frozen', result: frozen }))
    })
    await mount()
    await click('Run screening')
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(container.textContent).toContain('does not match this candidate and job')
    expect(container.textContent).not.toContain('direct quote')
    wrong = false
    await click('Retry status')
    await act(async () => vi.advanceTimersByTimeAsync(0))
    expect(container.textContent).toContain('Frozen replay of a historical run.')
})

it('does not expose a late request response after changing candidate or job', async () => {
    const late = deferred()
    mock.api.mockImplementation((path) => (path === '/me/screening-capabilities' ? Promise.resolve(capabilities) : late.promise))
    await mount()
    await click('Run screening')
    await mount('job-2')
    await act(async () => late.resolve(run('requested')))
    await act(async () => vi.advanceTimersByTimeAsync(5000))
    expect(container.textContent).not.toContain('Run status: requested')
    expect(mock.api.mock.calls.filter(([path]) => path === '/me/screening-runs/run-1')).toHaveLength(0)
})
