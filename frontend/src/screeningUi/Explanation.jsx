import React, { useCallback, useEffect, useState } from 'react'
import { CheckCircle2, CircleDashed, Info, Lightbulb, Link2 } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { useScreeningStatus } from '../screening'
import { Dialog, ErrorState, FormError, Pill } from '../ui'
import ui from '../ui.module.css'
import styles from '../pages/Screening.module.css'

export const pct = (v) => (v == null ? 'Not yet' : `${Math.round(v * 100)}%`)

export function CoverageBar({ value, base }) {
    return (
        <div className={styles.bar} aria-label={`Requirement coverage ${pct(value)}`}>
            <div className={styles.barAgent} style={{ width: pct(value ?? 0) }} />
            <div className={styles.barBase} style={{ width: pct(base ?? 0) }} />
        </div>
    )
}

export function Notice({ children, role = 'note' }) {
    return (
        <div className={styles.notice} role={role}>
            <Info size={18} aria-hidden="true" style={{ flex: 'none', marginTop: 2 }} />
            <span>{children}</span>
        </div>
    )
}

// How the coverage was worked out, from the screening status: stated skills only, or with
// automated reading that is still being checked.
export function EvidenceNotice() {
    const status = useScreeningStatus(true)
    if (!status.enabled) return null
    if (!status.agents) return <Notice>Based on skills stated in resumes only.</Notice>
    if (!status.qualified) return <Notice>Some evidence comes from automated reading that is still being checked.</Notice>
    return null
}

// The screening state of an application row as a pill, or null once its coverage is current.
export function screeningPill(a) {
    if (a.rescreening) return { tone: 'muted', label: 'Checking again' }
    if (a.screening_status === 'pending' || a.screening_status === 'waiting') return { tone: 'muted', label: 'Being checked' }
    if (a.screening_status === 'cannot_screen') return { tone: 'warning', label: 'Could not be read' }
    if (a.screening_status === 'resume_removed') return { tone: 'muted', label: 'Resume removed' }
    return null
}

export const isBusy = (a) => a.rescreening || a.screening_status === 'pending' || a.screening_status === 'waiting'

export const NOT_ENGLISH = 'Resume not in English: coverage not reliable'

export function Quote({ text, span }) {
    if (!text) return null
    const at = span ? text.indexOf(span) : -1
    if (at < 0) return <p className={styles.evidence}>“{text}”</p>
    return (
        <p className={styles.evidence}>
            “{text.slice(0, at)}
            <mark className={styles.mark}>{span}</mark>
            {text.slice(at + span.length)}”
        </p>
    )
}

export const licence = (l) => (l ? ` (${l})` : '')

const ROUTE = {
    linked: { label: 'In the resume', tone: 'success', icon: CheckCircle2 },
    resolved: { label: 'In the resume', tone: 'success', icon: Link2 },
    inferred: { label: 'Related experience', tone: 'warning', icon: Lightbulb },
    missing: { label: 'Not shown', tone: 'muted', icon: CircleDashed },
}

export function RequirementRow({ r, quotes = true }) {
    const route = ROUTE[r.route] || ROUTE.missing
    const Icon = route.icon
    const ev = r.evidence || {}
    return (
        <li className={styles.reqRow}>
            <Icon size={18} aria-hidden="true" className={styles[`icon_${r.route}`]} />
            <div className={styles.reqBody}>
                <div className={styles.skillHead}>
                    <span className={styles.skillLabel}>{r.label}</span>
                    <span>
                        <Pill tone={route.tone}>{route.label}</Pill>{' '}
                        <Pill tone="muted">{r.weight === 1 ? 'Required' : 'Nice to have'}</Pill>
                        {r.source === 'employer' && (
                            <>
                                {' '}
                                <Pill tone="muted">Added by the employer</Pill>
                            </>
                        )}
                    </span>
                </div>
                {quotes && (r.route === 'linked' || r.route === 'resolved') && <Quote text={ev.sentence} span={ev.span} />}
                {r.route === 'resolved' && ev.passage?.url && (
                    <p className={styles.evidence}>
                        Explained by{' '}
                        <a href={ev.passage.url} target="_blank" rel="noreferrer">
                            {ev.passage.title}
                        </a>{' '}
                        on Wikipedia{licence(ev.passage.licence)}
                    </p>
                )}
                {r.route === 'inferred' && (
                    <>
                        <p className={styles.evidence}>
                            Implied by related experience
                            {ev.held_label && (
                                <>
                                    {' '}
                                    in <strong>{ev.held_label}</strong>
                                </>
                            )}
                            , so it counts half{quotes && ev.quote ? ':' : '.'}
                        </p>
                        {quotes && <Quote text={ev.quote} />}
                    </>
                )}
            </div>
        </li>
    )
}

// Review requests on one application. The candidate sees them; the company can also answer open ones.
export function ReviewRequests({ applicationId, canAnswer = false, refreshKey = 0 }) {
    const [items, setItems] = useState(null)
    const [answers, setAnswers] = useState({})
    const [error, setError] = useState(null)
    const load = useCallback(() => {
        api(`/applications/${applicationId}/review-requests`).then(
            (b) => setItems(b.items),
            (e) => setError(e.message)
        )
    }, [applicationId])
    useEffect(() => {
        if (applicationId) load()
    }, [applicationId, load, refreshKey])
    const answer = async (rid) => {
        setError(null)
        try {
            await api(`/applications/${applicationId}/review-requests/${rid}`, { method: 'PATCH', body: { answer: answers[rid].trim() } })
            setAnswers((a) => ({ ...a, [rid]: '' }))
            load()
        } catch (e) {
            setError(e.message)
        }
    }
    if (!items?.length) return error ? <FormError message={error} /> : null
    return (
        <>
            <h3 className={styles.sectionTitle}>Review requests</h3>
            <FormError message={error} />
            <ul className={styles.reqList}>
                {items.map((r) => (
                    <li key={r.id} className={styles.reqRow}>
                        <div className={styles.reqBody}>
                            <p className={ui.hint}>Asked {formatDate(r.created_at)}</p>
                            <p className={styles.message}>{r.message}</p>
                            {r.answer ? (
                                <>
                                    <p className={ui.hint}>Answered {formatDate(r.answered_at)}</p>
                                    <p className={styles.message}>{r.answer}</p>
                                </>
                            ) : canAnswer ? (
                                <>
                                    <textarea
                                        className={ui.textarea}
                                        aria-label="Your answer"
                                        maxLength={4000}
                                        value={answers[r.id] || ''}
                                        onChange={(e) => setAnswers((a) => ({ ...a, [r.id]: e.target.value }))}
                                    />
                                    <button
                                        type="button"
                                        className="btn contained small"
                                        style={{ marginTop: '0.5rem' }}
                                        disabled={!answers[r.id]?.trim()}
                                        onClick={() => answer(r.id)}
                                    >
                                        Send answer
                                    </button>
                                </>
                            ) : (
                                <p className={ui.hint}>Not answered yet.</p>
                            )}
                        </div>
                    </li>
                ))}
            </ul>
        </>
    )
}

export function ExplanationDialog({ applicationId, title, onClose, canAnswer = false }) {
    const [data, setData] = useState(null)
    const [error, setError] = useState(null)
    useEffect(() => {
        if (!applicationId) return
        setData(null)
        setError(null)
        api(`/applications/${applicationId}/explanation`).then(setData, (e) => setError(e.message))
    }, [applicationId])
    const reqs = data?.requirements || []
    return (
        <Dialog
            open={Boolean(applicationId)}
            title={title || 'Why this coverage'}
            onClose={onClose}
            maxWidth={760}
            actions={
                <button type="button" className="btn contained" onClick={onClose}>
                    Close
                </button>
            }
        >
            {error && <ErrorState message={error} />}
            {data && (
                <>
                    <EvidenceNotice />
                    {data.language_flag === 'not_english' && <Notice>{NOT_ENGLISH}</Notice>}
                    {!data.quotes_shown && <Notice>Resume details are no longer shown for this application.</Notice>}
                    <div className={styles.summary}>
                        <div className={styles.stat}>
                            <div className={styles.statValue}>{pct(data.scores?.final)}</div>
                            <div className={styles.statLabel}>requirement coverage</div>
                        </div>
                        <div className={styles.stat}>
                            <div className={styles.statValue}>{pct(data.scores?.base)}</div>
                            <div className={styles.statLabel}>from skills stated in the resume</div>
                        </div>
                        <div className={styles.stat}>
                            <div className={styles.statValue}>
                                {reqs.filter((r) => r.route !== 'missing').length}/{reqs.length}
                            </div>
                            <div className={styles.statLabel}>requirements shown</div>
                        </div>
                    </div>
                    <ul className={styles.reqList}>
                        {[...reqs]
                            .sort((a, b) => (a.route === 'missing') - (b.route === 'missing'))
                            .map((r) => (
                                <RequirementRow key={r.esco_uri} r={r} quotes={data.quotes_shown} />
                            ))}
                    </ul>
                    {canAnswer && <ReviewRequests applicationId={applicationId} canAnswer />}
                </>
            )}
        </Dialog>
    )
}
