import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import styles from './ScreeningPanel.module.css'

const POLL_MS = 5000
const CAPABILITY_MS = 30000
const configs = [
    ['B', 'B'],
    ['BU', 'B+U'],
    ['BT', 'B+T'],
    ['BTU', 'B+T+U'],
]
const origins = { B: 'Direct', U: 'Resolved', T_base: 'Inferred (base context)', T_both: 'Inferred (combined context)' }
const display = (value) => (typeof value === 'string' && value ? value.replaceAll('_', ' ') : 'unavailable')
const number = (value) => (typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—')
const stageNames = { B: 'Direct skill matching', U: 'Term resolution', T_base: 'Transfer inference', T_both: 'Combined inference' }
const activeStatuses = ['requested', 'running']
const resultStatuses = ['done', 'partial']
const visibleRun = (value) => (resultStatuses.includes(value.status) ? value : { ...value, result: null })

function belongsToPair(value, jobId, candidateId) {
    return (
        value?.run_id &&
        value.job_id === jobId &&
        value.candidate_id === candidateId &&
        (!value.result || value.result.execution_mode === value.execution_mode)
    )
}

function SourceQuote({ source }) {
    if (!source || typeof source.quote !== 'string' || !source.quote) return null
    return (
        <blockquote className={styles.quote}>
            <span>{display(source.source_kind)} source</span>
            <q>{source.quote}</q>
        </blockquote>
    )
}

function ScreeningResult({ result }) {
    const requirements = Array.isArray(result.requirements) ? result.requirements : []
    const evidence = Array.isArray(result.evidence) ? result.evidence : []
    const contributions = Array.isArray(result.contributions) ? result.contributions : []
    return (
        <div className={styles.result}>
            <p>
                <strong>Execution:</strong>{' '}
                {result.execution_mode === 'live'
                    ? 'Live'
                    : result.execution_mode === 'frozen'
                      ? 'Frozen replay (historical, not fresh inference)'
                      : 'Unknown'}
            </p>
            <p>
                Weighted requirement coverage. The screening cutoff is <strong>0.25</strong>. Scores are not hiring probabilities or
                measures of accuracy.
            </p>
            <div className={styles.tableWrap}>
                <table className={styles.table}>
                    <caption>Coverage by configuration</caption>
                    <thead>
                        <tr>
                            <th scope="col">Configuration</th>
                            <th scope="col">Coverage</th>
                            <th scope="col">Screening status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {configs.map(([key, label]) => {
                            const entry = result.configurations?.[key]
                            const valid = entry?.status === 'ready' && typeof entry.score === 'number' && Number.isFinite(entry.score)
                            return (
                                <tr key={key}>
                                    <th scope="row">{label}</th>
                                    <td>{valid ? number(entry.score) : '—'}</td>
                                    <td>
                                        {valid
                                            ? entry.advances === true
                                                ? 'Meets cutoff'
                                                : entry.advances === false
                                                  ? 'Below cutoff'
                                                  : 'Decision unavailable'
                                            : entry?.status === 'ready'
                                              ? 'unavailable'
                                              : display(entry?.status)}
                                    </td>
                                </tr>
                            )
                        })}
                    </tbody>
                </table>
            </div>
            <h4>Stage status</h4>
            <ul className={styles.stages}>
                {['B', 'U', 'T_base', 'T_both'].map((key) => (
                    <li key={key}>
                        <strong>{key.replaceAll('_', ' ')}:</strong> {display(result.stages?.[key]?.status)}
                        {result.stages?.[key]?.reason ? ` — ${result.stages[key].reason}` : ''}
                    </li>
                ))}
            </ul>
            <h4>Requirement contributions</h4>
            <p className={styles.hint}>
                Each configuration uses the maximum eligible evidence credit for a requirement; credits are not added together.
            </p>
            {requirements.length === 0 && <p>No requirements were available for scoring.</p>}
            {requirements.map((requirement, index) => {
                const contribution = contributions.find((item) => item.requirement_uri === requirement.uri)
                return (
                    <div className={styles.requirement} key={`${requirement.uri}-${index}`}>
                        <strong>{requirement.label || requirement.uri || 'Requirement'}</strong>
                        <span className={styles.hint}> · Weight {number(requirement.weight)}</span>
                        <p className={styles.credits}>
                            {configs.map(([key, label]) => (
                                <span key={key}>
                                    {label}: {number(contribution?.credits?.[key])}
                                </span>
                            ))}
                        </p>
                        {(requirement.source_mentions || []).map((quote, i) => (
                            <SourceQuote key={i} source={quote} />
                        ))}
                    </div>
                )
            })}
            <h4>Evidence</h4>
            <p className={styles.hint}>
                Accepted quotes are verified against their source text. Literal quote verification does not establish semantic support or
                causal model influence.
            </p>
            {evidence.length === 0 && <p>No evidence was supplied.</p>}
            {evidence.map((item, index) => (
                <div className={styles.evidence} key={item.evidence_id || index}>
                    <strong>{origins[item.origin] || display(item.origin)}</strong> · {display(item.status)}
                    {item.uri ? ` · ${requirements.find((r) => r.uri === item.uri)?.label || item.uri}` : ''}
                    {typeof item.credit === 'number' ? ` · Credit ${number(item.credit)}` : ''}
                    {item.relation ? ` · Relation ${item.relation}` : ''}
                    {item.status === 'accepted' && <SourceQuote source={item.source} />}
                </div>
            ))}
            {result.limitations?.length > 0 && (
                <>
                    <h4>Limitations</h4>
                    <ul className={styles.stages}>
                        {result.limitations.map((limitation, i) => (
                            <li key={i}>{limitation}</li>
                        ))}
                    </ul>
                </>
            )}
        </div>
    )
}

// A new component instance belongs to exactly one candidate/job pair, even if a parent
// swaps cards without closing the dialog. Unmount cleanup invalidates all late responses.
export default function ScreeningPanel({ jobId, candidateId }) {
    return <ScreeningForPair key={`${candidateId}:${jobId}`} jobId={jobId} candidateId={candidateId} />
}

function ScreeningForPair({ jobId, candidateId }) {
    const [capability, setCapability] = useState(null)
    const [capabilityError, setCapabilityError] = useState(null)
    const [capabilityAttempt, setCapabilityAttempt] = useState(0)
    const [runId, setRunId] = useState(null)
    const [run, setRun] = useState(null)
    const [restoring, setRestoring] = useState(true)
    const [error, setError] = useState(null)
    const [submitting, setSubmitting] = useState(false)
    const [pollAttempt, setPollAttempt] = useState(0)
    const generation = useRef(0)
    const submittingRef = useRef(false)

    useEffect(() => {
        let active = true
        const current = generation.current
        const restore = async () => {
            try {
                const latest = await api('/me/screening-runs', { params: { job_id: jobId } })
                if (!active || generation.current !== current || !belongsToPair(latest, jobId, candidateId)) return
                setRun(visibleRun(latest))
                setRunId(latest.run_id)
            } catch {
                // The run button remains available if the history read fails.
            } finally {
                if (active && generation.current === current) setRestoring(false)
            }
        }
        restore()
        return () => {
            active = false
        }
    }, [jobId, candidateId])

    useEffect(() => {
        let active = true
        let timer
        const load = async () => {
            try {
                const value = await api('/me/screening-capabilities')
                if (!active) return
                setCapability(value)
                setCapabilityError(null)
            } catch (err) {
                if (!active) return
                setCapability(null)
                setCapabilityError(err.message || 'Screening capabilities unavailable.')
            }
            if (active) timer = setTimeout(load, CAPABILITY_MS)
        }
        load()
        return () => {
            active = false
            clearTimeout(timer)
        }
    }, [capabilityAttempt])

    useEffect(() => {
        if (!runId) return undefined
        let active = true
        const pollGeneration = generation.current
        let timer
        const poll = async () => {
            try {
                const value = await api(`/me/screening-runs/${encodeURIComponent(runId)}`)
                if (!active || generation.current !== pollGeneration) return
                if (value?.run_id !== runId || !belongsToPair(value, jobId, candidateId)) {
                    setRun(null)
                    setError('The screening response does not match this candidate and job.')
                    return
                }
                // Non-terminal and stale responses never expose retained result content.
                setRun(visibleRun(value))
                setError(null)
                if (['requested', 'running', 'done', 'partial'].includes(value.status)) timer = setTimeout(poll, POLL_MS)
            } catch (err) {
                if (!active || generation.current !== pollGeneration) return
                if (err.status === 404) setRunId(null)
                setRun(null)
                setError(err.message || 'Could not load the screening run.')
            }
        }
        timer = setTimeout(poll, 0)
        return () => {
            active = false
            clearTimeout(timer)
        }
    }, [runId, jobId, candidateId, pollAttempt])
    useEffect(
        () => () => {
            generation.current += 1
        },
        []
    )

    const request = async () => {
        if (submittingRef.current) return
        submittingRef.current = true
        const current = ++generation.current
        setSubmitting(true)
        setError(null)
        setRun(null)
        setRunId(null)
        try {
            const response = await api('/me/screening-runs', { method: 'POST', body: { job_id: jobId } })
            if (generation.current !== current) return
            if (!response.run_id || response.job_id !== jobId || response.candidate_id !== candidateId) {
                setError('The screening request did not match this candidate and job.')
                return
            }
            setRun({ ...response, result: null })
            setRunId(response.run_id)
            setPollAttempt((n) => n + 1)
        } catch (err) {
            if (generation.current !== current) return
            if (err.code === 'screening_run_in_progress' && err.details?.run_id) {
                setRun({ status: 'requested', execution_mode: 'live', result: null })
                setRunId(err.details.run_id)
                setPollAttempt((n) => n + 1)
            } else setError(err.message || 'Could not start screening.')
        } finally {
            if (generation.current === current) {
                submittingRef.current = false
                setSubmitting(false)
            }
        }
    }
    const inProgress = submitting || activeStatuses.includes(run?.status)
    const workerUnavailable = capability?.worker_status === 'unavailable'
    const retryStatus = Boolean(error && runId)
    const progress = run?.progress
    let actionLabel = runId ? 'Run screening again' : 'Run screening'
    if (submitting) actionLabel = 'Requesting…'
    else if (restoring) actionLabel = 'Checking previous run…'
    else if (run?.status === 'requested') actionLabel = 'Screening queued…'
    else if (run?.status === 'running') actionLabel = 'Screening in progress…'
    else if (retryStatus) actionLabel = 'Retry status'
    else if (workerUnavailable) actionLabel = 'Screening unavailable'
    else if (error || run?.status === 'failed' || run?.status === 'stale') actionLabel = 'Retry screening'
    return (
        <section className={styles.panel} aria-label="Selected-job screening">
            <h3>Screen this job</h3>
            <p className={styles.hint}>
                Run a separate weighted requirement coverage analysis for this job. Your matching score and model stay unchanged.
            </p>
            <div className={styles.capability}>
                <strong>Service availability:</strong>{' '}
                {capability ? display(capability.worker_status) : capabilityError ? 'unavailable' : 'checking…'}
                {capabilityError && (
                    <p role="status">
                        {capabilityError}{' '}
                        <button type="button" className={styles.link} onClick={() => setCapabilityAttempt((n) => n + 1)}>
                            Check again
                        </button>
                    </p>
                )}
                {capability && (
                    <ul className={styles.stages}>
                        {['B', 'U', 'T'].map((key) => (
                            <li key={key}>
                                {key}: {display(capability.stages?.[key]?.status)}
                                {capability.stages?.[key]?.reason ? ` — ${capability.stages[key].reason}` : ''}
                            </li>
                        ))}
                    </ul>
                )}
                {workerUnavailable && (
                    <p role="status">
                        A worker is needed to start a new screening run.{' '}
                        <button type="button" className={styles.link} onClick={() => setCapabilityAttempt((n) => n + 1)}>
                            Check again
                        </button>
                    </p>
                )}
            </div>
            <button
                type="button"
                className="btn outlined"
                onClick={() => {
                    if (retryStatus) {
                        setError(null)
                        setPollAttempt((n) => n + 1)
                    } else request()
                }}
                disabled={restoring || inProgress || (workerUnavailable && !retryStatus)}
            >
                {actionLabel}
            </button>
            {error && <p role="alert">{error}</p>}
            {run && (
                <div aria-live="polite">
                    <p>
                        <strong>Run status:</strong> {run.status === 'partial' ? 'Partial' : display(run.status)}
                        {run.execution_mode ? ` · ${display(run.execution_mode)}` : ''}
                    </p>
                    {activeStatuses.includes(run.status) && (
                        <p role="status">
                            {run.status === 'requested' ? 'Waiting for the screening worker' : 'Screening is running'}
                            {typeof progress?.stage === 'string' ? ` · ${stageNames[progress.stage] || display(progress.stage)}` : ''}
                            {typeof progress?.detail === 'string' ? ` · ${progress.detail}` : ''}
                            {Number.isFinite(progress?.completed) && Number.isFinite(progress?.total)
                                ? ` · ${progress.completed} of ${progress.total}`
                                : ''}
                            . You can close this panel and return to this run.
                        </p>
                    )}
                    {run.status === 'failed' && <p role="alert">{run.error?.message || 'Screening failed. Try again.'}</p>}
                    {run.status === 'stale' && <p role="alert">This screening is stale because an input changed. Run screening again.</p>}
                    {['done', 'partial'].includes(run.status) && !run.result && <p role="status">The screening result is unavailable.</p>}
                    {['done', 'partial'].includes(run.status) && run.result && <ScreeningResult result={run.result} />}
                </div>
            )}
        </section>
    )
}
