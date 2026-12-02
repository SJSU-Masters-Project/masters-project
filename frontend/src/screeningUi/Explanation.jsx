import React, { useEffect, useState } from 'react'
import { CheckCircle2, CircleDashed, Lightbulb, Link2 } from 'lucide-react'
import { api } from '../api'
import { Dialog, ErrorState, Pill } from '../ui'
import styles from '../pages/Screening.module.css'

export const pct = (v) => (v == null ? '–' : `${Math.round(v * 100)}%`)

export function CoverageBar({ value, base }) {
    return (
        <div className={styles.bar} aria-label={`Requirement coverage ${pct(value)}`}>
            <div className={styles.barAgent} style={{ width: pct(value ?? 0) }} />
            <div className={styles.barBase} style={{ width: pct(base ?? 0) }} />
        </div>
    )
}

function Quote({ text, span }) {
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

const ROUTE = {
    linked: { label: 'In the resume', tone: 'success', icon: CheckCircle2 },
    resolved: { label: 'In the resume', tone: 'success', icon: Link2 },
    inferred: { label: 'Related experience', tone: 'warning', icon: Lightbulb },
    missing: { label: 'Not shown', tone: 'muted', icon: CircleDashed },
}

export function RequirementRow({ r }) {
    const route = ROUTE[r.route] || ROUTE.missing
    const Icon = route.icon
    return (
        <li className={styles.reqRow}>
            <Icon size={18} aria-hidden="true" className={styles[`icon_${r.route}`]} />
            <div className={styles.reqBody}>
                <div className={styles.skillHead}>
                    <span className={styles.skillLabel}>{r.label}</span>
                    <span>
                        <Pill tone={route.tone}>{route.label}</Pill>{' '}
                        <Pill tone="muted">{r.weight === 1 ? 'Required' : 'Nice to have'}</Pill>
                    </span>
                </div>
                {r.route === 'linked' && <Quote text={r.sentence} span={r.span} />}
                {r.route === 'resolved' && (
                    <>
                        <Quote text={r.sentence} span={r.span} />
                        {r.passage?.url && (
                            <p className={styles.evidence}>
                                “{r.span}” is explained by{' '}
                                <a href={r.passage.url} target="_blank" rel="noreferrer">
                                    {r.passage.title}
                                </a>{' '}
                                on Wikipedia
                            </p>
                        )}
                    </>
                )}
                {r.route === 'inferred' && (
                    <>
                        <p className={styles.evidence}>
                            Not stated, but implied by related experience in <strong>{r.evidence_label}</strong>, so it counts half:
                        </p>
                        <Quote text={r.quote} />
                    </>
                )}
            </div>
        </li>
    )
}

export function ExplanationDialog({ applicationId, title, onClose }) {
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
                    <div className={styles.summary}>
                        <div className={styles.stat}>
                            <div className={styles.statValue}>{pct(data.scores?.final)}</div>
                            <div className={styles.statLabel}>requirement coverage</div>
                        </div>
                        <div className={styles.stat}>
                            <div className={styles.statValue}>{pct(data.scores?.base)}</div>
                            <div className={styles.statLabel}>from skills named in the resume</div>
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
                                <RequirementRow key={r.esco_uri} r={r} />
                            ))}
                    </ul>
                </>
            )}
        </Dialog>
    )
}
