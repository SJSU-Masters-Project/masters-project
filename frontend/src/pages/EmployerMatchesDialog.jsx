import React, { useCallback, useEffect, useRef, useState } from 'react'
import { RefreshCw } from 'lucide-react'
import { api } from '../api'
import { Dialog, ErrorState, Pill } from '../ui'
import { formatScore } from './CareerMatchPage'

const POLL_MS = 3000

export function JobMatchesDialog({ job, onClose }) {
    const [runId, setRunId] = useState(null)
    const [status, setStatus] = useState('loading')
    const [model, setModel] = useState(null)
    const [items, setItems] = useState([])
    const [error, setError] = useState(null)
    const [requesting, setRequesting] = useState(false)
    const [selectedCandidate, setSelectedCandidate] = useState(null)
    const [explanation, setExplanation] = useState(null)
    const [explanationError, setExplanationError] = useState(null)
    const timerRef = useRef(null)

    const clearTimer = () => {
        if (timerRef.current) {
            clearTimeout(timerRef.current)
            timerRef.current = null
        }
    }

    const loadMatches = useCallback(
        async (explicitRunId = null) => {
            if (!job) return
            try {
                const res = await api(`/jobs/${job.id}/matches`, {
                    params: explicitRunId ? { run_id: explicitRunId, limit: 20 } : { limit: 20 },
                })
                setRunId(res.run_id || explicitRunId)
                setStatus(res.status)
                setModel(res.model || null)
                setItems(res.status === 'done' ? res.items || [] : [])
                setError(null)
            } catch (err) {
                setItems([])
                setStatus('unavailable')
                setError(err.message || 'Unable to load matched candidates.')
            }
        },
        [job]
    )

    useEffect(() => {
        clearTimer()
        setRunId(null)
        setStatus('loading')
        setModel(null)
        setItems([])
        setError(null)
        setSelectedCandidate(null)
        setExplanation(null)
        setExplanationError(null)
        if (job) loadMatches()
        return clearTimer
    }, [job, loadMatches])

    useEffect(() => {
        clearTimer()
        if (!job || !runId || !['requested', 'running'].includes(status)) return undefined
        let active = true
        const poll = async () => {
            try {
                const run = await api(`/jobs/${job.id}/matching-runs/${encodeURIComponent(runId)}`)
                if (!active) return
                setStatus(run.status)
                setModel(run.model || null)
                if (run.status === 'done') {
                    await loadMatches(runId)
                } else if (run.status === 'failed') {
                    setError(run.error?.message || 'Matching run failed.')
                } else if (['requested', 'running'].includes(run.status)) {
                    timerRef.current = setTimeout(poll, POLL_MS)
                }
            } catch (err) {
                if (!active) return
                setStatus('unavailable')
                setError(err.message || 'Unable to check matching run.')
            }
        }
        timerRef.current = setTimeout(poll, 0)
        return () => {
            active = false
            clearTimer()
        }
    }, [job, runId, status, loadMatches])

    const triggerRun = async () => {
        if (!job || requesting) return
        setRequesting(true)
        setError(null)
        setItems([])
        setSelectedCandidate(null)
        setExplanation(null)
        try {
            const res = await api(`/jobs/${job.id}/matching-runs`, { method: 'POST', body: {} })
            setRunId(res.run_id)
            setModel(res.model)
            setStatus(res.status)
        } catch (err) {
            if (err.code === 'matching_run_in_progress' && err.details?.run_id) {
                setRunId(err.details.run_id)
                setStatus('requested')
            } else {
                setStatus('unavailable')
                setError(err.message || 'Unable to start matching run.')
            }
        } finally {
            setRequesting(false)
        }
    }

    const inspectFit = async (candidate) => {
        if (!job || !runId) return
        setSelectedCandidate(candidate)
        setExplanation(null)
        setExplanationError(null)
        try {
            const res = await api(`/jobs/${job.id}/matches/explanation`, {
                params: { candidate_id: candidate.id, run_id: runId },
            })
            setExplanation(res)
        } catch (err) {
            setExplanationError(err.message || 'Public evidence is unavailable.')
        }
    }

    return (
        <Dialog
            open={Boolean(job)}
            title={job ? `Matched public candidates — ${job.title}` : ''}
            onClose={onClose}
            actions={
                <>
                    <button
                        type="button"
                        className="btn outlined small"
                        onClick={triggerRun}
                        disabled={requesting || ['requested', 'running'].includes(status)}
                    >
                        <RefreshCw size={14} aria-hidden="true" /> {runId ? 'Recompute matches' : 'Match candidates'}
                    </button>
                    <button type="button" className="btn contained small" onClick={onClose}>
                        Close
                    </button>
                </>
            }
        >
            <p style={{ fontSize: '0.85rem', marginTop: 0 }}>
                Only candidates with <strong>public profiles</strong> are ranked. Private resumes and hidden profile sections are never
                included.
            </p>
            {model && (
                <p style={{ fontSize: '0.8rem', opacity: 0.8 }}>
                    Model: {model.name} · Score type: {model.score_type} · Status: {status.replaceAll('_', ' ')}
                </p>
            )}
            {status === 'not_run' && <p>No matching run for this job yet. Select Match candidates to rank public profiles.</p>}
            {['requested', 'running'].includes(status) && <p role="status">Matching {status}…</p>}
            {status === 'stale' && (
                <p role="alert">Job details or public candidate profiles changed. Recompute matches to see current rankings.</p>
            )}
            {(status === 'failed' || status === 'unavailable') && (
                <ErrorState message={error || 'Matching is currently unavailable.'} onRetry={() => loadMatches()} />
            )}
            {status === 'done' && items.length === 0 && <p>No eligible public candidate profiles found.</p>}
            {status === 'done' && items.length > 0 && (
                <ul style={{ listStyle: 'none', padding: 0, display: 'grid', gap: '0.75rem' }}>
                    {items.map((item) => (
                        <li
                            key={item.candidate.id}
                            style={{
                                border: '1px solid var(--color-border, #e2e8f0)',
                                borderRadius: 10,
                                padding: '0.75rem',
                            }}
                        >
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem' }}>
                                <div>
                                    <strong>{item.candidate.full_name || 'Public candidate'}</strong>
                                    {item.candidate.headline ? ` · ${item.candidate.headline}` : ''}
                                    <div style={{ fontSize: '0.8rem', opacity: 0.8 }}>
                                        Rank {item.rank} · Score {formatScore(item.score)} · Evidence:{' '}
                                        {item.evidence_status?.replaceAll('_', ' ')}
                                    </div>
                                </div>
                                <button type="button" className="btn outlined small" onClick={() => inspectFit(item.candidate)}>
                                    View fit
                                </button>
                            </div>
                            {item.candidate.skills?.length > 0 && (
                                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.5rem' }}>
                                    {item.candidate.skills.slice(0, 8).map((s) => (
                                        <Pill key={s}>{s}</Pill>
                                    ))}
                                </div>
                            )}
                        </li>
                    ))}
                </ul>
            )}
            {selectedCandidate && (
                <div style={{ marginTop: '1rem', paddingTop: '0.75rem', borderTop: '1px solid var(--color-border, #e2e8f0)' }}>
                    <h4 style={{ margin: '0 0 0.5rem' }}>
                        Public profile evidence — {selectedCandidate.full_name || selectedCandidate.id}
                    </h4>
                    {explanationError ? (
                        <p role="alert">{explanationError}</p>
                    ) : explanation ? (
                        <div style={{ fontSize: '0.85rem' }}>
                            <p>
                                <strong>Status:</strong> {explanation.explanation_status?.replaceAll('_', ' ')} · <strong>Kind:</strong>{' '}
                                {explanation.evidence_kind?.replaceAll('_', ' ')} · <strong>Attribution:</strong>{' '}
                                {explanation.attribution_method?.replaceAll('_', ' ')}
                            </p>
                            <p>
                                <strong>Evidenced:</strong>{' '}
                                {explanation.matched_skills?.length ? explanation.matched_skills.join(', ') : 'None'}
                            </p>
                            <p>
                                <strong>Not evidenced:</strong>{' '}
                                {explanation.not_evidenced_skills?.length ? explanation.not_evidenced_skills.join(', ') : 'None'}
                            </p>
                            {explanation.evidence?.map((ev, i) => (
                                <blockquote key={i} style={{ margin: '0.35rem 0', paddingLeft: '0.6rem', borderLeft: '3px solid #94a3b8' }}>
                                    <strong>{ev.requirement}</strong> ({ev.source_kind}): {ev.quote}
                                </blockquote>
                            ))}
                        </div>
                    ) : (
                        <p role="status">Loading public evidence…</p>
                    )}
                </div>
            )}
        </Dialog>
    )
}
