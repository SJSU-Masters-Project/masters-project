import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, ListChecks, Loader2, Lock, Users } from 'lucide-react'
import { api, downloadFile } from '../api'
import { detailLines, formatDate } from '../format'
import { Link } from '../router'
import { useScreeningStatus } from '../screening'
import { useSession } from '../session'
import { Dialog, EmptyState, ErrorState, FormError, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, Toast, cx } from '../ui'
import ui from '../ui.module.css'
import { CoverageBar, EvidenceNotice, ExplanationDialog, NOT_ENGLISH, Quote, isBusy, pct, screeningPill } from '../screeningUi/Explanation'
import styles from './Screening.module.css'

const POLL_MS = 3000

function WeightSelect({ value, onChange, label }) {
    return (
        <select
            className={cx(ui.select, styles.inlineSelect)}
            aria-label={`How much ${label} matters`}
            value={String(value)}
            onChange={(e) => onChange(Number(e.target.value))}
        >
            <option value="1">Required</option>
            <option value="0.5">Nice to have</option>
        </select>
    )
}

const weightPill = (w) => <Pill tone={w === 1 ? 'success' : 'muted'}>{w === 1 ? 'Required' : 'Nice to have'}</Pill>

function SavedList({ frozen }) {
    return (
        <>
            <p className={ui.hint} style={{ marginBottom: '0.75rem' }}>
                Saved {formatDate(frozen.frozen_at)}. Required skills count fully; nice-to-have ones count half.
            </p>
            <ul className={styles.reqList}>
                {frozen.requirements.map((r) => (
                    <li key={r.esco_uri} className={styles.reqRow}>
                        <div className={styles.reqBody}>
                            <div className={styles.skillHead}>
                                <span className={styles.skillLabel}>{r.label}</span>
                                <span>
                                    {weightPill(r.weight)}
                                    {r.source === 'employer' && (
                                        <>
                                            {' '}
                                            <Pill tone="muted">Added by you</Pill>
                                        </>
                                    )}
                                </span>
                            </div>
                            <Quote text={r.sentence} span={r.span} />
                        </div>
                    </li>
                ))}
            </ul>
        </>
    )
}

// The employer's review of a proposal: keep or drop each row, set how much it matters, and place the
// terms that could not be matched to a skill.
function Review({ jobId, data, onSaved, onChanged }) {
    const [keep, setKeep] = useState(() => Object.fromEntries(data.proposed.map((r) => [r.esco_uri, true])))
    const [weight, setWeight] = useState(() => Object.fromEntries(data.proposed.map((r) => [r.esco_uri, r.weight === 1 ? 1 : 0.5])))
    const [pick, setPick] = useState({})
    const [matchWeight, setMatchWeight] = useState(() => Object.fromEntries(data.needs_match.map((m) => [m.name, m.required ? 1 : 0.5])))
    const [confirm, setConfirm] = useState(false)
    const [busy, setBusy] = useState(false)
    const [error, setError] = useState(null)

    const rows = [
        ...data.proposed.filter((r) => keep[r.esco_uri]).map((r) => ({ esco_uri: r.esco_uri, weight: weight[r.esco_uri] })),
        ...data.needs_match.filter((m) => pick[m.name]).map((m) => ({ esco_uri: pick[m.name], weight: matchWeight[m.name] })),
    ].filter((r, i, all) => all.findIndex((x) => x.esco_uri === r.esco_uri) === i)

    const save = async () => {
        setBusy(true)
        setError(null)
        try {
            await api(`/jobs/${jobId}/requirements`, { method: 'PUT', body: { requirements: rows } })
            setConfirm(false)
            onSaved()
        } catch (err) {
            setConfirm(false)
            if (err.code === 'job_changed') onChanged()
            else if (err.code === 'requirements_not_ready') {
                setError({ message: 'The requirements are still being read. Please try again in a moment.' })
            } else {
                setError({ message: err.message || 'Could not save the requirements.', lines: detailLines(err.details) })
            }
        } finally {
            setBusy(false)
        }
    }

    return (
        <>
            <p className={ui.hint} style={{ marginBottom: '0.75rem' }}>
                Read from the job description. Untick anything that is not really a requirement, choose how much each one matters, then
                save.
            </p>
            <FormError message={error?.message} lines={error?.lines} />
            <ul className={styles.reqList}>
                {data.proposed.map((r) => (
                    <li key={r.esco_uri} className={cx(styles.reqRow, !keep[r.esco_uri] && styles.dropped)}>
                        <input
                            type="checkbox"
                            checked={Boolean(keep[r.esco_uri])}
                            onChange={(e) => setKeep((k) => ({ ...k, [r.esco_uri]: e.target.checked }))}
                            aria-label={`Keep ${r.label}`}
                        />
                        <div className={styles.reqBody}>
                            <div className={styles.skillHead}>
                                <span className={styles.skillLabel}>{r.label}</span>
                                {keep[r.esco_uri] && (
                                    <WeightSelect
                                        label={r.label}
                                        value={weight[r.esco_uri]}
                                        onChange={(w) => setWeight((cur) => ({ ...cur, [r.esco_uri]: w }))}
                                    />
                                )}
                            </div>
                            <Quote text={r.sentence} span={r.span} />
                        </div>
                    </li>
                ))}
            </ul>
            {data.needs_match.length > 0 && (
                <>
                    <h2 className={styles.sectionTitle}>Terms we could not place</h2>
                    <ul className={styles.reqList}>
                        {data.needs_match.map((m) => (
                            <li key={m.name} className={styles.reqRow}>
                                <div className={styles.reqBody}>
                                    <p className={styles.skillLabel} style={{ margin: 0 }}>
                                        We could not place “{m.name}”
                                    </p>
                                    <div className={styles.pickRow}>
                                        <select
                                            className={cx(ui.select, styles.inlineSelect)}
                                            aria-label={`Skill for ${m.name}`}
                                            value={pick[m.name] || ''}
                                            onChange={(e) => setPick((p) => ({ ...p, [m.name]: e.target.value }))}
                                        >
                                            <option value="">Leave it out</option>
                                            {m.candidates.map((c) => (
                                                <option key={c.esco_uri} value={c.esco_uri}>
                                                    {c.label}
                                                </option>
                                            ))}
                                        </select>
                                        {pick[m.name] && (
                                            <WeightSelect
                                                label={m.name}
                                                value={matchWeight[m.name]}
                                                onChange={(w) => setMatchWeight((cur) => ({ ...cur, [m.name]: w }))}
                                            />
                                        )}
                                    </div>
                                </div>
                            </li>
                        ))}
                    </ul>
                </>
            )}
            <button
                type="button"
                className="btn contained"
                style={{ marginTop: '1rem' }}
                disabled={busy || rows.length === 0}
                onClick={() => setConfirm(true)}
            >
                <Lock size={16} aria-hidden="true" /> Save {rows.length} requirements
            </button>
            <Dialog
                open={confirm}
                title="Save these requirements?"
                onClose={() => !busy && setConfirm(false)}
                actions={
                    <>
                        <button type="button" className="btn outlined" disabled={busy} onClick={() => setConfirm(false)}>
                            Cancel
                        </button>
                        <button type="button" className="btn contained" disabled={busy} onClick={save}>
                            Save
                        </button>
                    </>
                }
            >
                <p>Saving updates the requirements every applicant is compared with; open applications are checked again.</p>
            </Dialog>
        </>
    )
}

function Requirements({ jobId, data, reload, notify }) {
    const retry = async () => {
        try {
            await api(`/jobs/${jobId}/requirements/retry`, { method: 'POST' })
            reload()
        } catch (err) {
            notify('error', err.message)
        }
    }
    const saved = data.frozen && <SavedList frozen={data.frozen} />
    if (data.status === 'frozen') return saved

    let proposal = null
    if (data.status === 'pending')
        proposal = <EmptyState icon={Loader2}>Reading the job description... This page updates by itself.</EmptyState>
    else if (data.status === 'failed')
        proposal = (
            <EmptyState
                action={
                    <button type="button" className="btn contained" onClick={retry}>
                        Try again
                    </button>
                }
            >
                We could not read the requirements from this job description.
            </EmptyState>
        )
    else if (data.status === 'proposed')
        proposal = (
            <Review
                key={data.revision}
                jobId={jobId}
                data={data}
                onChanged={() => {
                    notify('error', 'The job was edited while you were reviewing. Please review the new proposal.')
                    reload()
                }}
                onSaved={() => {
                    notify('success', 'Requirements saved. Open applications are checked again.')
                    reload()
                }}
            />
        )
    if (!saved) return proposal
    return (
        <>
            <h2 className={styles.sectionTitle} style={{ marginTop: 0 }}>
                In use now
            </h2>
            {saved}
            <h2 className={styles.sectionTitle}>New proposal to review</h2>
            <p className={ui.hint} style={{ marginBottom: '0.75rem' }}>
                The job was edited, so its description was read again. Applicants are compared with the saved requirements until you save
                these.
            </p>
            {proposal}
        </>
    )
}

const STATUSES = [
    ['new', 'New'],
    ['reviewing', 'Reviewing'],
    ['shortlisted', 'Shortlisted'],
    ['declined', 'Declined'],
    ['hired', 'Hired'],
]

function routeCounts(a) {
    const r = a.routes || {}
    return [
        [(r.linked || 0) + (r.resolved || 0), 'in the resume'],
        [r.inferred || 0, 'from related experience'],
        [r.missing || 0, 'not shown'],
    ]
        .filter(([n]) => n)
        .map(([n, label]) => `${n} ${label}`)
        .join(', ')
}

function Applicants({ items, setItems, notify }) {
    const [open, setOpen] = useState(null)
    if (items.length === 0) return <EmptyState>No one has applied yet.</EmptyState>
    const setStatus = async (a, status) => {
        try {
            await api(`/applications/${a.id}`, { method: 'PATCH', body: { status } })
            setItems((cur) => cur.map((x) => (x.id === a.id ? { ...x, status } : x)))
        } catch (err) {
            if (err.status === 409) setItems((cur) => cur.map((x) => (x.id === a.id ? { ...x, status: 'withdrawn' } : x)))
            else notify('error', err.message)
        }
    }
    const resume = async (a, name) => {
        try {
            await downloadFile(`/applications/${a.id}/resume`, `${name} resume`)
        } catch (err) {
            notify('error', err.message)
        }
    }
    return (
        <>
            <EvidenceNotice />
            <div className={styles.legend}>
                <span>
                    <span className={styles.swatch} style={{ background: 'var(--color-primary)' }} />
                    Stated in the resume
                </span>
                <span>
                    <span className={styles.swatch} style={{ background: 'var(--color-accent)' }} />
                    Implied by related experience or explained terms
                </span>
            </div>
            <ul className={styles.reqList}>
                {items.map((a) => {
                    const name = (a.applicant && (a.name || a.applicant.personal?.fullName)) || 'Applicant'
                    const p = a.applicant?.personal || {}
                    const state = screeningPill(a)
                    return (
                        <li key={a.id} className={cx(ui.card, styles.applicant)}>
                            <div className={styles.applicantInfo}>
                                <div className={styles.skillLabel}>{name}</div>
                                <div className={ui.hint}>
                                    {[p.location, p.email, p.phone, `Applied ${formatDate(a.applied_at)}`].filter(Boolean).join(' · ')}
                                </div>
                                {a.scores && a.requirements > 0 && (
                                    <div className={ui.hint}>
                                        {a.requirements} requirements: {routeCounts(a)}
                                    </div>
                                )}
                                <div className={styles.pills}>
                                    {state && <Pill tone={state.tone}>{state.label}</Pill>}
                                    {a.language_flag === 'not_english' && <Pill tone="warning">{NOT_ENGLISH}</Pill>}
                                </div>
                            </div>
                            {a.scores && (
                                <div className={styles.coverage}>
                                    <CoverageBar value={a.scores.final} base={a.scores.base} />
                                    <strong>{pct(a.scores.final)}</strong>
                                    <span className={ui.hint}>From skills matched directly: {pct(a.scores.base)}</span>
                                </div>
                            )}
                            <div className={styles.rowActions}>
                                {a.status === 'withdrawn' ? (
                                    <Pill tone="muted">Withdrawn</Pill>
                                ) : (
                                    <select
                                        className={cx(ui.select, styles.inlineSelect)}
                                        aria-label={`Status of ${name}`}
                                        value={a.status}
                                        onChange={(e) => setStatus(a, e.target.value)}
                                    >
                                        {STATUSES.map(([v, l]) => (
                                            <option key={v} value={v}>
                                                {l}
                                            </option>
                                        ))}
                                    </select>
                                )}
                                <button type="button" className="btn outlined small" onClick={() => setOpen({ ...a, name })}>
                                    Explain
                                </button>
                                {a.applicant && (
                                    <button type="button" className="btn outlined small" onClick={() => resume(a, name)}>
                                        Resume
                                    </button>
                                )}
                            </div>
                        </li>
                    )
                })}
            </ul>
            <ExplanationDialog
                applicationId={open?.id}
                title={open && `${open.name}: requirement by requirement`}
                onClose={() => setOpen(null)}
                canAnswer
            />
        </>
    )
}

export default function JobScreeningPage({ id, notFound = null }) {
    const { isLoggedIn, isEmployer, isAdmin } = useSession()
    const allowed = isEmployer || isAdmin
    const screening = useScreeningStatus(allowed)
    const [job, setJob] = useState(null)
    const [reqs, setReqs] = useState(null)
    const [apps, setApps] = useState(null)
    const [tab, setTab] = useState(() =>
        new URLSearchParams(window.location.search).get('tab') === 'requirements' ? 'requirements' : 'applicants'
    )
    const [error, setError] = useState(null)
    const [toast, setToast] = useState(null)
    const closeToast = useCallback(() => setToast(null), [])
    const timer = useRef(null)

    // Polls while the requirements are being read or any applicant is still being checked.
    const load = useCallback(async () => {
        clearTimeout(timer.current)
        try {
            const [j, r, a] = await Promise.all([api(`/jobs/${id}`), api(`/jobs/${id}/requirements`), api(`/jobs/${id}/applications`)])
            setJob(j)
            setReqs(r)
            setApps(a.items)
            setError(null)
            if (r.status === 'pending' || a.items.some(isBusy)) timer.current = setTimeout(load, POLL_MS)
        } catch (err) {
            setError(err.message)
        }
    }, [id])
    useEffect(() => {
        if (isLoggedIn && allowed && screening.enabled) load()
        return () => clearTimeout(timer.current)
    }, [isLoggedIn, allowed, screening.enabled, load])

    if (!isLoggedIn) return <LoginRequired message="Sign in as the employer to see applicants." />
    if (screening.loaded && !screening.enabled) return notFound
    const tabs = [
        ['applicants', `Applicants${apps ? ` (${apps.length})` : ''}`, Users],
        ['requirements', 'Requirements', ListChecks],
    ]
    return (
        <Page>
            <Link to="/employer" className={styles.back}>
                <ArrowLeft size={16} aria-hidden="true" /> Company
            </Link>
            <PageHeader
                icon={Users}
                title={job ? job.title : 'Applicants'}
                subtitle="Listed by how much of the job's requirements each resume shows, then by when they applied. The order only helps you read the list; nobody is turned down by it."
            />
            {error && <ErrorState message={error} onRetry={load} />}
            {!job && !error && <SkeletonGrid count={3} height={80} />}
            {job && (
                <>
                    <div className={styles.tabs} role="tablist">
                        {tabs.map(([key, label, Icon]) => (
                            <button
                                key={key}
                                type="button"
                                role="tab"
                                aria-selected={tab === key}
                                className={cx('btn small', tab === key ? 'contained' : 'outlined')}
                                onClick={() => setTab(key)}
                            >
                                <Icon size={16} aria-hidden="true" /> {label}
                            </button>
                        ))}
                    </div>
                    {tab === 'applicants' && (
                        <Applicants items={apps} setItems={setApps} notify={(severity, message) => setToast({ severity, message })} />
                    )}
                    {tab === 'requirements' && (
                        <Requirements
                            jobId={id}
                            data={reqs}
                            reload={load}
                            notify={(severity, message) => setToast({ severity, message })}
                        />
                    )}
                </>
            )}
            <Toast toast={toast} onClose={closeToast} />
        </Page>
    )
}
