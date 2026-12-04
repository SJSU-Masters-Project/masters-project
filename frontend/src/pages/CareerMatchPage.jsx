import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Heart, RefreshCw, Search, Sparkles, Upload } from 'lucide-react'
import { api } from '../api'
import { completeness } from '../careerMatch/matching'
import { loadSaved, storeSaved } from '../careerMatch/savedJobs'
import { deriveSkills } from '../profile/adapters'
import { EMPLOYMENT_TYPES, WORK_MODES, employmentLabel, workModeLabel } from '../format'
import { Link, navigate } from '../router'
import { useSession } from '../session'
import { Dialog, EmptyState, ErrorState, LoginRequired, Page, PageHeader, Pill, Toast } from '../ui'
import ScreeningPanel from '../screening/ScreeningPanel'
import styles from './CareerMatch.module.css'

const PAGE_SIZE = 20
const REFRESH_MS = 5000
const MAX_RESUME_BYTES = 5 * 1024 * 1024
const DEFAULT_MODEL = 'minilm_cosine_v1'
const EXPERIMENTAL_GNN_MODEL = 'gnn_residual_v1'
const EXPERIMENTAL_GNN_ENABLED = import.meta.env.VITE_MATCHING_EXPERIMENTAL_GNN === 'true'
const MODERNBERT_MODEL = 'modernbert_listwise_v1'
const MODERNBERT_ENABLED = import.meta.env.VITE_MATCHING_MODERNBERT === 'true'
const RESUME_ACCEPT = '.pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document'
const NETWORK_ERR_RE = /failed to fetch|load failed|networkerror|network request failed/i

function formatUnavailableError(err, fallback) {
    const msg = typeof err?.message === 'string' ? err.message.trim() : ''
    if (!msg || NETWORK_ERR_RE.test(msg)) {
        return 'The matching service is currently unreachable. Please check that the server is running and try again.'
    }
    return msg || fallback
}
const initials = (name) =>
    (name || '')
        .trim()
        .split(/\s+/)
        .map((p) => p[0])
        .slice(0, 2)
        .join('')
        .toUpperCase() || '—'

export function formatScore(score) {
    return typeof score === 'number' && Number.isFinite(score) ? score.toFixed(4) : 'Unavailable'
}

function ModelIdentity({ model }) {
    if (!model) return null
    const isCalibrated = model.score_type === 'calibrated_probability' || model.name === MODERNBERT_MODEL
    const isExperimental = Boolean(model.experimental)
    const badgeClass = isCalibrated
        ? `${styles.modelBadge} ${styles.modelBadgeCalibrated}`
        : isExperimental
          ? `${styles.modelBadge} ${styles.modelBadgeExperimental}`
          : styles.modelBadge
    const badgeText = isCalibrated
        ? 'Calibrated Cross-Encoder'
        : isExperimental
          ? 'Experimental GNN'
          : 'Bi-Encoder Baseline'
    const headline = isCalibrated
        ? 'ModernBERT-base (149M) · Listwise Distilled & Platt Calibrated'
        : isExperimental
          ? 'Heterogeneous GraphSAGE Residual Scorer'
          : 'Frozen all-MiniLM-L6-v2 Cosine Similarity (Uncalibrated)'
    const shortRev = model.revision ? model.revision.slice(0, 12) : null
    return (
        <div className={`${styles.modelBanner} ${isCalibrated ? styles.modelBannerCalibrated : ''}`}>
            <div className={styles.modelBannerTop}>
                <span className={badgeClass}>{badgeText}</span>
                <span className={styles.modelTitle}>{headline}</span>
            </div>
            {isCalibrated && (
                <div className={styles.modelPills}>
                    <span className={styles.modelPill}>Teacher: Qwen2.5-7B CheckEval (10k listwise slates)</span>
                    <span className={styles.modelPill}>Platt Calibrated Probability</span>
                    <span className={styles.modelPill}>1,024-tok Full Body · No Demographic Headers</span>
                    {shortRev && <span className={styles.modelPill}>SHA: {shortRev}</span>}
                </div>
            )}
            <p className={styles.modelMetaLine}>
                Model: {model.name} · Score type: {model.score_type}
                {model.checkpoint ? ` · Checkpoint: ${model.checkpoint}` : ''}
                {model.revision ? ` · Revision: ${model.revision}` : ''}
                {model.experimental ? ' · Experimental' : ''}
            </p>
        </div>
    )
}

function JobCard({ item, scoreType, saved, onToggleSave, onViewFit }) {
    const { job, rank, score } = item
    const hasScore = typeof score === 'number' && Number.isFinite(score)
    const isCalibrated = scoreType === 'calibrated_probability'
    const jobSkills = Array.isArray(job.skills) ? job.skills : []
    const evStatus = item.evidence_status || 'unavailable'
    const evReady = evStatus === 'ready'
    return (
        <article className={styles.job}>
            <div className={styles.jobTop}>
                <div className={styles.company}>
                    <div className={styles.logo} aria-hidden="true">
                        {(job.company?.name || '?')[0]}
                    </div>
                    <div>
                        <h3 className={styles.role}>{job.title}</h3>
                        <p className={styles.jobMeta}>
                            {[job.company?.name, job.location, workModeLabel(job.work_mode)].filter(Boolean).join(' · ')}
                        </p>
                        <p className={styles.jobMeta}>{employmentLabel(job.employment_type)}</p>
                    </div>
                </div>
                <span
                    className={`${styles.score} ${!hasScore ? styles.scoreNone : isCalibrated ? styles.scoreCalibrated : ''}`}
                >
                    Rank {rank} · Score {formatScore(score)}
                    {hasScore && isCalibrated ? ` (${(score * 100).toFixed(1)}% fit prob.)` : ''}
                </span>
            </div>
            {jobSkills.length > 0 && (
                <div className={styles.chips}>
                    {jobSkills.slice(0, 8).map((s) => (
                        <span key={s.name} className={styles.chip}>
                            {s.name}
                            {s.required ? ' (req)' : ''}
                        </span>
                    ))}
                </div>
            )}
            <div className={styles.jobBottom}>
                <p className={styles.why}>
                    <span className={evReady ? styles.evidenceReady : styles.evidenceNone}>
                        Evidence: {evStatus.replaceAll('_', ' ')}
                    </span>
                </p>
                <div className={styles.jobActions}>
                    <button type="button" className="btn outlined small" onClick={() => onToggleSave(job.id)} aria-pressed={saved}>
                        <Heart size={14} aria-hidden="true" fill={saved ? 'currentColor' : 'none'} /> {saved ? 'Saved' : 'Save'}
                    </button>
                    <button type="button" className="btn contained small" onClick={() => onViewFit(job)}>
                        View fit →
                    </button>
                </div>
            </div>
        </article>
    )
}

function Explanation({ data }) {
    const attribution =
        data.attribution_method === 'gnnexplainer'
            ? 'GNNExplainer (experimental)'
            : (data.attribution_method || 'not computed').replaceAll('_', ' ')
    return (
        <div>
            <ModelIdentity model={data.model} />
            <p>
                <strong>Explanation status:</strong> {data.explanation_status?.replaceAll('_', ' ') || 'unavailable'}
            </p>
            <p>
                <strong>Evidence kind:</strong> {(data.evidence_kind || 'unavailable').replaceAll('_', ' ')}.{' '}
                <strong>Score attribution:</strong> {attribution}.
            </p>
            <p className={styles.footnote}>
                Document evidence identifies source text; it does not establish what caused the model score. Not evidenced does not mean you
                lack a skill.
            </p>
            <p>
                <strong>Requirements evidenced:</strong> {data.matched_skills?.length ? data.matched_skills.join(', ') : 'None reported'}
            </p>
            <p>
                <strong>Requirements not evidenced:</strong>{' '}
                {data.not_evidenced_skills?.length ? data.not_evidenced_skills.join(', ') : 'None reported'}
            </p>
            {data.evidence?.length > 0 && (
                <>
                    <h3>Source evidence</h3>
                    <ul className={styles.dialogList}>
                        {data.evidence.map((item, index) => (
                            <li key={`${item.source_id}-${item.start}-${index}`}>
                                <strong>{item.requirement}</strong> — {item.source_kind}{' '}
                                <blockquote className={styles.quote}>{item.quote}</blockquote>
                            </li>
                        ))}
                    </ul>
                </>
            )}
            {data.graph_paths?.length > 0 && (
                <>
                    <h3>Supplied graph paths</h3>
                    <p className={styles.footnote}>
                        Paths are not proof of causal score attribution. Raw edge mask weights are experimental and not percentage score
                        contributions.
                    </p>
                    <ul className={styles.dialogList}>
                        {data.graph_paths.map((path, index) => (
                            <li key={index}>
                                {path && typeof path === 'object' && !Array.isArray(path) && path.skill ? (
                                    <>
                                        <strong>{path.skill}</strong> ({path.kind || 'edge'})
                                        {typeof path.mask_mean_forward_reverse === 'number'
                                            ? ` · Mask weight: ${path.mask_mean_forward_reverse.toFixed(4)}`
                                            : ''}
                                        {typeof path.deletion_probe?.signed_score_drop === 'number'
                                            ? ` · Deletion score delta: ${path.deletion_probe.signed_score_drop.toFixed(4)}`
                                            : ''}
                                        {path.source_mentions?.length > 0 && (
                                            <blockquote className={styles.quote}>
                                                {path.source_mentions[0].source_kind}: {path.source_mentions[0].quote}
                                            </blockquote>
                                        )}
                                    </>
                                ) : (
                                    <code>{typeof path === 'string' ? path : JSON.stringify(path)}</code>
                                )}
                            </li>
                        ))}
                    </ul>
                </>
            )}
        </div>
    )
}

export default function CareerMatchPage({
    experimentalGnnEnabled = EXPERIMENTAL_GNN_ENABLED,
    modernbertEnabled = MODERNBERT_ENABLED,
} = {}) {
    const session = useSession()
    return (
        <CareerMatchContent
            key={session.user?.id || 'signed-out'}
            session={session}
            experimentalGnnEnabled={experimentalGnnEnabled}
            modernbertEnabled={modernbertEnabled}
        />
    )
}

function CareerMatchContent({ session, experimentalGnnEnabled, modernbertEnabled }) {
    const { user, isLoggedIn, isCandidate } = session
    const [profile, setProfile] = useState(null)
    const [profileError, setProfileError] = useState(null)
    const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL)
    const [runId, setRunId] = useState(null)
    const [runStatus, setRunStatus] = useState('loading')
    const [runError, setRunError] = useState(null)
    const [model, setModel] = useState(null)
    const [page, setPage] = useState(null)
    const [busy, setBusy] = useState(false)
    const [requesting, setRequesting] = useState(false)
    const [hasRequested, setHasRequested] = useState(false)
    const [reload, setReload] = useState(0)
    const [pollVersion, setPollVersion] = useState(0)
    const [tab, setTab] = useState('all')
    const [input, setInput] = useState('')
    const [q, setQ] = useState('')
    const [employmentType, setEmploymentType] = useState('')
    const [workMode, setWorkMode] = useState('')
    const [offset, setOffset] = useState(0)
    const [saved, setSaved] = useState(() => new Set(loadSaved()))
    const [fit, setFit] = useState(null)
    const [explanation, setExplanation] = useState(null)
    const [explanationError, setExplanationError] = useState(null)
    const [toast, setToast] = useState(null)
    const [uploading, setUploading] = useState(false)
    const fileInput = useRef(null)
    const requestSequence = useRef(0)
    const listSequence = useRef(0)
    const matchesRef = useRef(null)
    const eligible = isLoggedIn && isCandidate && Boolean(user?.id)

    useEffect(() => storeSaved(saved), [saved])
    useEffect(() => {
        const timer = setTimeout(() => {
            setQ(input.trim())
            setOffset(0)
        }, 300)
        return () => clearTimeout(timer)
    }, [input])
    useEffect(() => {
        let active = true
        if (!eligible) {
            setProfile(null)
            return () => {
                active = false
            }
        }
        api('/profiles/me').then(
            (value) => {
                if (active) {
                    setProfile(value)
                    setProfileError(null)
                }
            },
            (err) => {
                if (active) {
                    setProfile(null)
                    setProfileError(err.code === 'profile_not_found' ? null : err.message)
                }
            }
        )
        return () => {
            active = false
        }
    }, [eligible, user?.id, reload])

    // Every effect owns one request chain and schedules the next only after it settles.
    // Cleanup invalidates late results when filters, account, run, or component change.
    useEffect(() => {
        if (!eligible || requesting || (hasRequested && !runId)) return undefined
        let active = true
        const sequence = ++listSequence.current
        const load = async () => {
            try {
                const result = await api('/me/matches', {
                    params: { run_id: runId, q, employment_type: employmentType, work_mode: workMode, limit: PAGE_SIZE, offset },
                })
                if (!active || sequence !== listSequence.current) return
                setPage(result.status === 'done' ? result : null)
                setModel(result.model || null)
                setRunStatus(result.status)
                if (result.status !== 'failed') setRunError(null)
                if (!runId && result.run_id) {
                    setRunId(result.run_id)
                }
                if (result.status !== 'done') setFit(null)
            } catch (err) {
                if (!active || sequence !== listSequence.current) return
                setPage(null)
                setFit(null)
                setRunStatus('unavailable')
                setRunError(formatUnavailableError(err, 'Unable to load matches.'))
            }
        }
        setBusy(true)
        load().finally(() => {
            if (active) setBusy(false)
        })
        return () => {
            active = false
        }
    }, [eligible, user?.id, runId, q, employmentType, workMode, offset, reload, requesting, hasRequested])

    // Poll the exact requested run, without overlapping calls. Recheck completed runs to
    // detect edits made in another tab; a stale run immediately hides its old evidence.
    useEffect(() => {
        if (!eligible || !runId) return undefined
        let active = true
        let timer
        const poll = async () => {
            try {
                const run = await api(`/me/matching-runs/${encodeURIComponent(runId)}`)
                if (!active) return
                setModel(run.model || null)
                setRunStatus(run.status)
                setRunError(run.status === 'failed' ? run.error?.message || 'The matching run failed.' : null)
                if (run.status !== 'done') {
                    listSequence.current += 1
                    setPage(null)
                    setFit(null)
                }
                if (run.status === 'done') setReload((n) => n + 1)
                if (['requested', 'running', 'done'].includes(run.status)) timer = setTimeout(poll, REFRESH_MS)
            } catch (err) {
                if (!active) return
                listSequence.current += 1
                setPage(null)
                setFit(null)
                setRunStatus('unavailable')
                setRunError(formatUnavailableError(err, 'Unable to check the matching run.'))
            }
        }
        timer = setTimeout(poll, runStatus === 'requested' || runStatus === 'running' ? 0 : REFRESH_MS)
        return () => {
            active = false
            clearTimeout(timer)
        }
    }, [eligible, user?.id, runId, pollVersion])

    useEffect(() => {
        const refresh = () => {
            if (document.visibilityState === 'visible') {
                setReload((n) => n + 1)
                setPollVersion((n) => n + 1)
            }
        }
        window.addEventListener('focus', refresh)
        document.addEventListener('visibilitychange', refresh)
        return () => {
            window.removeEventListener('focus', refresh)
            document.removeEventListener('visibilitychange', refresh)
        }
    }, [])

    useEffect(() => {
        setExplanation(null)
        setExplanationError(null)
        if (!fit || !runId || !user?.id || runStatus !== 'done') return undefined
        let active = true
        api('/matches/explanation', { params: { run_id: runId, candidate_id: user.id, job_id: fit.id } }).then(
            (result) => {
                if (!active) return
                if (result.run_id !== runId || result.candidate_id !== user.id || result.job_id !== fit.id) {
                    setExplanationError('The explanation does not match this result. Please retry.')
                    return
                }
                setExplanation(result)
            },
            (err) => {
                if (!active) return
                if (err.code === 'matching_result_stale' || err.code === 'matching_evidence_invalid') {
                    listSequence.current += 1
                    setPage(null)
                    setFit(null)
                    if (err.code === 'matching_result_stale') setRunStatus('stale')
                    else {
                        setRunStatus('unavailable')
                        setRunError('Source evidence could not be validated. Recompute matches or try again later.')
                    }
                    return
                }
                setExplanationError(err.message || 'Explanation unavailable.')
            }
        )
        return () => {
            active = false
        }
    }, [fit, runId, user?.id, runStatus])

    const requestMatches = async () => {
        if (requesting) return
        const sequence = ++requestSequence.current
        listSequence.current += 1
        setHasRequested(true)
        setRequesting(true)
        setModel(null)
        setRunStatus('requested')
        setRunError(null)
        setPage(null)
        setFit(null)
        setRunId(null)
        setOffset(0)
        try {
            const payload = selectedModel === DEFAULT_MODEL ? {} : { model: selectedModel }
            const result = await api('/me/matching-runs', { method: 'POST', body: payload })
            if (sequence !== requestSequence.current) return
            setModel(result.model)
            setRunId(result.run_id)
            setRunStatus(result.status)
        } catch (err) {
            if (sequence !== requestSequence.current) return
            if (err.code === 'matching_run_in_progress' && err.details?.run_id) {
                setRunId(err.details.run_id)
                setRunStatus('requested')
            } else {
                setRunStatus('unavailable')
                setRunError(formatUnavailableError(err, 'Unable to request matching.'))
            }
        } finally {
            if (sequence === requestSequence.current) setRequesting(false)
        }
    }
    useEffect(
        () => () => {
            requestSequence.current += 1
        },
        [user?.id]
    )

    const toggleSave = (id) =>
        setSaved((prev) => {
            const next = new Set(prev)
            if (next.has(id)) next.delete(id)
            else next.add(id)
            return next
        })
    const skills = useMemo(() => deriveSkills(profile?.sections), [profile])
    const complete = useMemo(() => completeness(profile), [profile])
    const visible = tab === 'saved' ? (page?.items || []).filter((item) => saved.has(item.job.id)) : page?.items || []
    const closeToast = useCallback(() => setToast(null), [])
    const closeFit = useCallback(() => setFit(null), [])
    const upload = async (event) => {
        const file = event.target.files?.[0]
        event.target.value = ''
        if (!file) return
        if (file.size > MAX_RESUME_BYTES) {
            setToast({ severity: 'error', message: 'That file is over 5 MB.' })
            return
        }
        setUploading(true)
        try {
            const form = new FormData()
            form.append('file', file)
            await api('/resumes', { method: 'POST', form })
            setPage(null)
            setFit(null)
            setRunStatus('stale')
            setToast({
                severity: 'success',
                message: 'Resume uploaded. Review your profile and run matching again if your inputs changed.',
            })
        } catch (err) {
            setToast({ severity: 'error', message: err.message || 'Upload failed.' })
        } finally {
            setUploading(false)
        }
    }

    let body
    if (!isLoggedIn) body = <LoginRequired message="Please log in to see your CareerMatch suggestions." />
    else if (!isCandidate) body = <EmptyState>CareerMatch is available to student and candidate accounts.</EmptyState>
    else
        body = (
            <>
                <section className={styles.hero}>
                    <p className={styles.eyebrow}>YOUR AI CAREER COPILOT</p>
                    <h2 className={styles.heroTitle}>Find the right role. Build the skills to get there.</h2>
                    <p className={styles.heroText}>Explore ranked opportunities and review the source evidence for each role.</p>
                    <button
                        type="button"
                        className="btn contained"
                        onClick={() => matchesRef.current?.scrollIntoView({ behavior: 'smooth' })}
                    >
                        Explore matches
                    </button>
                </section>
                <div className={styles.stats}>
                    <div className={styles.stat}>
                        <p className={styles.statLabel}>Ranked opportunities</p>
                        <strong className={styles.statValue}>{page?.total ?? '—'}</strong>
                        <span className={styles.statCaption}>Current filters</span>
                    </div>
                    <div className={styles.stat}>
                        <p className={styles.statLabel}>Run status</p>
                        <strong className={styles.statValue}>{runStatus.replaceAll('_', ' ')}</strong>
                        <span className={styles.statCaption}>Current matching run</span>
                    </div>
                    <div className={styles.stat}>
                        <p className={styles.statLabel}>Profile completeness</p>
                        <strong className={styles.statValue}>{profile ? `${complete.percent}%` : '—'}</strong>
                        <span className={styles.statCaption}>
                            {complete.firstMissing ? `Add ${complete.firstMissing} to improve` : 'Your profile'}
                        </span>
                    </div>
                    <div className={styles.stat}>
                        <p className={styles.statLabel}>Saved opportunities</p>
                        <strong className={styles.statValue}>{saved.size}</strong>
                        <span className={styles.statCaption}>Your shortlist</span>
                    </div>
                </div>
                <div className={styles.layout}>
                    <section ref={matchesRef}>
                        <div className={styles.panel}>
                            <div className={styles.panelHead}>
                                <div>
                                    <h2 className={styles.panelTitle}>Opportunities for you</h2>
                                    <p className={styles.panelSub}>Server-ranked suggestions, not automated hiring decisions.</p>
                                </div>
                                <div className={styles.modelSwitcher}>
                                    {(experimentalGnnEnabled || modernbertEnabled) && (
                                        <>
                                            <span className={styles.modelSwitcherLabel}>Ranker:</span>
                                            <select
                                                className={styles.select}
                                                value={selectedModel}
                                                onChange={(e) => setSelectedModel(e.target.value)}
                                                aria-label="Scoring model"
                                                disabled={requesting || ['requested', 'running'].includes(runStatus)}
                                            >
                                                <option value={DEFAULT_MODEL}>MiniLM cosine (default)</option>
                                                {modernbertEnabled && (
                                                    <option value={MODERNBERT_MODEL}>ModernBERT listwise (calibrated)</option>
                                                )}
                                                {experimentalGnnEnabled && (
                                                    <option value={EXPERIMENTAL_GNN_MODEL}>GNN residual (experimental)</option>
                                                )}
                                            </select>
                                        </>
                                    )}
                                    <button
                                        type="button"
                                        className="btn outlined small"
                                        onClick={requestMatches}
                                        disabled={requesting || ['requested', 'running'].includes(runStatus)}
                                    >
                                        <RefreshCw size={14} aria-hidden="true" /> {runId ? 'Recompute matches' : 'Find matches'}
                                    </button>
                                </div>
                            </div>
                            <ModelIdentity model={model} />
                            <div className={styles.tabs} role="tablist" aria-label="Opportunity lists">
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={tab === 'all'}
                                    className={`${styles.tab} ${tab === 'all' ? styles.tabActive : ''}`}
                                    onClick={() => setTab('all')}
                                >
                                    Recommended
                                </button>
                                <button
                                    type="button"
                                    role="tab"
                                    aria-selected={tab === 'saved'}
                                    className={`${styles.tab} ${tab === 'saved' ? styles.tabActive : ''}`}
                                    onClick={() => setTab('saved')}
                                >
                                    Saved jobs
                                </button>
                            </div>
                            <div className={styles.filters}>
                                <div className={styles.searchWrap}>
                                    <Search size={16} aria-hidden="true" />
                                    <input
                                        className={styles.search}
                                        value={input}
                                        onChange={(e) => setInput(e.target.value)}
                                        placeholder="Search roles, companies, skills…"
                                        aria-label="Search roles, companies, skills"
                                    />
                                </div>
                                <select
                                    className={styles.select}
                                    value={employmentType}
                                    onChange={(e) => {
                                        setEmploymentType(e.target.value)
                                        setOffset(0)
                                    }}
                                    aria-label="Employment type"
                                >
                                    <option value="">All types</option>
                                    {EMPLOYMENT_TYPES.map((t) => (
                                        <option key={t.value} value={t.value}>
                                            {t.label}
                                        </option>
                                    ))}
                                </select>
                                <select
                                    className={styles.select}
                                    value={workMode}
                                    onChange={(e) => {
                                        setWorkMode(e.target.value)
                                        setOffset(0)
                                    }}
                                    aria-label="Work mode"
                                >
                                    <option value="">Any location</option>
                                    {WORK_MODES.map((m) => (
                                        <option key={m.value} value={m.value}>
                                            {m.label}
                                        </option>
                                    ))}
                                </select>
                            </div>
                            {busy && !page ? <p role="status">Loading matches…</p> : null}
                            {runStatus === 'not_run' && <p className={styles.empty}>No matching run yet. Select Find matches to start.</p>}
                            {['requested', 'running'].includes(runStatus) && (
                                <p role="status" className={styles.empty}>
                                    Matching {runStatus}. This page will update when the run finishes.
                                </p>
                            )}
                            {runStatus === 'failed' && <ErrorState message={runError || 'The matching run failed. Try again.'} />}
                            {runStatus === 'stale' && (
                                <p role="alert" className={styles.empty}>
                                    Your profile, resume, or available jobs changed. Recompute matches to see current results.
                                </p>
                            )}
                            {runStatus === 'unavailable' && (
                                <ErrorState
                                    message={runError || 'Matching is unavailable.'}
                                    onRetry={() => {
                                        if (!runId && hasRequested) requestMatches()
                                        else {
                                            setReload((n) => n + 1)
                                            setPollVersion((n) => n + 1)
                                        }
                                    }}
                                />
                            )}
                            {runStatus === 'done' && page && (
                                <>
                                    {tab === 'saved' && (
                                        <p className={styles.footnote}>
                                            Saved jobs on this results page. Use the page controls to see more.
                                        </p>
                                    )}
                                    {visible.length ? (
                                        visible.map((item) => (
                                            <JobCard
                                                key={item.job.id}
                                                item={item}
                                                scoreType={model?.score_type}
                                                saved={saved.has(item.job.id)}
                                                onToggleSave={toggleSave}
                                                onViewFit={(job) => {
                                                    setExplanation(null)
                                                    setExplanationError(null)
                                                    setFit(job)
                                                }}
                                            />
                                        ))
                                    ) : (
                                        <p className={styles.empty}>
                                            {tab === 'saved'
                                                ? 'No saved jobs on this page.'
                                                : 'No matching opportunities found for these filters.'}
                                        </p>
                                    )}
                                    <div className={styles.pagination}>
                                        <button
                                            type="button"
                                            className="btn outlined small"
                                            disabled={offset === 0 || busy}
                                            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                                        >
                                            Previous
                                        </button>
                                        <span>
                                            {page.total
                                                ? `${offset + 1}–${Math.min(offset + page.items.length, page.total)} of ${page.total}`
                                                : '0 results'}
                                        </span>
                                        <button
                                            type="button"
                                            className="btn outlined small"
                                            disabled={offset + PAGE_SIZE >= page.total || busy}
                                            onClick={() => setOffset(offset + PAGE_SIZE)}
                                        >
                                            Next
                                        </button>
                                    </div>
                                    <p className={styles.footnote}>
                                        Scores are uncalibrated ranking values, not percentages or hiring probabilities.
                                    </p>
                                </>
                            )}
                        </div>
                    </section>
                    <section>
                        <div className={styles.panel}>
                            <div className={styles.panelHead}>
                                <h2 className={styles.panelTitle}>Your career profile</h2>
                                <Link to="/profile" className={styles.linkBtn}>
                                    Edit
                                </Link>
                            </div>
                            {profileError && <p role="alert">{profileError}</p>}
                            <div className={styles.profileTop}>
                                <div className={styles.avatar} aria-hidden="true">
                                    {initials(profile?.personal?.fullName || user.email)}
                                </div>
                                <div>
                                    <p className={styles.name}>{profile?.personal?.fullName || user.email}</p>
                                    <p className={styles.jobMeta}>
                                        {[profile?.career?.headline, profile?.personal?.location].filter(Boolean).join(' · ') ||
                                            'Add a headline on your profile'}
                                    </p>
                                </div>
                            </div>
                            <div className={styles.barRow}>
                                <span>Profile completeness</span>
                                <strong>{profile ? `${complete.percent}%` : '—'}</strong>
                            </div>
                            <div className={styles.barBg}>
                                <div className={styles.barFill} style={{ width: `${profile ? complete.percent : 0}%` }} />
                            </div>
                            <span className={styles.sectionLabel}>Profile skills</span>
                            {skills.length ? (
                                <ul className={styles.skillChips}>
                                    {skills.map((s) => (
                                        <li key={s}>
                                            <Pill>{s}</Pill>
                                        </li>
                                    ))}
                                </ul>
                            ) : (
                                <p className={styles.uploadHint}>Add skills to your profile.</p>
                            )}
                            <div className={styles.upload}>
                                <Upload size={22} className={styles.uploadIcon} aria-hidden="true" />
                                <div>
                                    <input ref={fileInput} type="file" accept={RESUME_ACCEPT} onChange={upload} hidden />
                                    <button
                                        type="button"
                                        className={styles.uploadBtn}
                                        onClick={() => fileInput.current?.click()}
                                        disabled={uploading}
                                    >
                                        {uploading ? 'Uploading…' : 'Upload your resume'}
                                    </button>
                                </div>
                                <p className={styles.uploadHint}>PDF or DOCX · Review your profile</p>
                            </div>
                        </div>
                        <div className={styles.panel}>
                            <h2 className={styles.panelTitle}>About these results</h2>
                            <p className={styles.panelSub}>
                                Ranking scores and document evidence are separate. A source quote is not an explanation of a model's score.
                            </p>
                        </div>
                    </section>
                </div>
            </>
        )
    return (
        <Page>
            <PageHeader
                icon={Sparkles}
                title="Your next opportunity starts here"
                subtitle="Discover roles that align with your skills, projects, and career goals."
                actions={
                    isLoggedIn &&
                    isCandidate && (
                        <button type="button" className="btn outlined" onClick={() => navigate('/resumes')}>
                            <Upload size={16} aria-hidden="true" /> Update resume
                        </button>
                    )
                }
            />
            {body}
            <Dialog
                open={Boolean(fit)}
                scrollBody
                title={fit ? `${fit.title} — ${fit.company?.name || ''}` : ''}
                onClose={closeFit}
                actions={
                    <>
                        <button type="button" className="btn outlined" onClick={closeFit}>
                            Close
                        </button>
                        {fit && (
                            <Link to={`/jobs/${fit.id}`} className="btn contained">
                                View job
                            </Link>
                        )}
                    </>
                }
            >
                {fit && user?.id && <ScreeningPanel jobId={fit.id} candidateId={user.id} />}
                <h3>Matching evidence</h3>
                {explanationError ? (
                    <p role="alert">{explanationError}</p>
                ) : explanation ? (
                    <Explanation data={explanation} />
                ) : (
                    <p role="status">Loading explanation…</p>
                )}
            </Dialog>
            <Toast toast={toast} onClose={closeToast} />
        </Page>
    )
}
