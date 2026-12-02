import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, ListChecks, Lock, Users } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { Link } from '../router'
import { useSession } from '../session'
import { EmptyState, ErrorState, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, Toast, cx } from '../ui'
import ui from '../ui.module.css'
import { CoverageBar, ExplanationDialog, pct } from '../screeningUi/Explanation'
import styles from './Screening.module.css'

function Requirements({ jobId, data, onFrozen, notify }) {
    const [removed, setRemoved] = useState(new Set())
    const [busy, setBusy] = useState(false)
    if (data.status === 'pending')
        return <EmptyState>Reading the job description for the skills it asks for. This takes a few seconds.</EmptyState>
    const frozen = data.status === 'frozen'
    const list = frozen ? data.frozen.requirements : data.proposed
    const toggle = (uri) =>
        setRemoved((cur) => {
            const next = new Set(cur)
            if (next.has(uri)) next.delete(uri)
            else next.add(uri)
            return next
        })
    const freeze = async () => {
        setBusy(true)
        try {
            onFrozen(await api(`/jobs/${jobId}/requirements/freeze`, { method: 'POST', body: { exclude: [...removed] } }))
            notify('success', 'Requirements saved. Every applicant is screened against them.')
        } catch (err) {
            notify('error', err.message)
        } finally {
            setBusy(false)
        }
    }
    return (
        <>
            <p className={ui.hint} style={{ marginBottom: '0.75rem' }}>
                {frozen
                    ? `Version ${data.frozen.version}, saved ${formatDate(data.frozen.frozen_at)}. Skills under required headings count fully; nice-to-have ones count half.`
                    : 'Read from the description. Untick anything that is not really a requirement, then save.'}
            </p>
            <ul className={styles.reqList}>
                {list.map((r) => (
                    <li key={r.esco_uri} className={styles.reqRow} style={removed.has(r.esco_uri) ? { opacity: 0.45 } : undefined}>
                        {!frozen && (
                            <input
                                type="checkbox"
                                checked={!removed.has(r.esco_uri)}
                                onChange={() => toggle(r.esco_uri)}
                                aria-label={`Keep ${r.label}`}
                            />
                        )}
                        <div className={styles.reqBody}>
                            <div className={styles.skillHead}>
                                <span className={styles.skillLabel}>{r.label}</span>
                                <span>
                                    <Pill tone={r.weight === 1 ? 'success' : 'muted'}>{r.weight === 1 ? 'Required' : 'Nice to have'}</Pill>
                                </span>
                            </div>
                            {r.sentence && (
                                <p className={styles.evidence}>
                                    “{r.sentence.split(r.span)[0]}
                                    <mark className={styles.mark}>{r.span}</mark>
                                    {r.sentence.split(r.span).slice(1).join(r.span)}”
                                </p>
                            )}
                        </div>
                    </li>
                ))}
            </ul>
            {!frozen && (
                <button type="button" className="btn contained" style={{ marginTop: '1rem' }} disabled={busy} onClick={freeze}>
                    <Lock size={16} aria-hidden="true" /> Save {list.length - removed.size} requirements
                </button>
            )}
        </>
    )
}

function Applicants({ jobId, items }) {
    const [open, setOpen] = useState(null)
    if (items.length === 0) return <EmptyState>No one has applied yet.</EmptyState>
    return (
        <>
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
                {items.map((a, i) => (
                    <li key={a.id} className={cx(ui.card, styles.applicant)}>
                        <span className={styles.rank}>{a.scores ? i + 1 : '–'}</span>
                        <div className={styles.applicantInfo}>
                            <div className={styles.skillLabel}>{a.name}</div>
                            <div className={ui.hint}>
                                Applied {formatDate(a.applied_at)}
                                {a.scores &&
                                    ` · ${(a.routes.linked || 0) + (a.routes.resolved || 0) + (a.routes.inferred || 0)} of ${a.requirements} requirements shown`}
                            </div>
                        </div>
                        {a.scores ? (
                            <>
                                <CoverageBar value={a.scores.final} base={a.scores.base} />
                                <strong style={{ minWidth: '3rem', textAlign: 'right' }}>{pct(a.scores.final)}</strong>
                                <button type="button" className="btn outlined small" onClick={() => setOpen(a)}>
                                    Explain
                                </button>
                            </>
                        ) : (
                            <Pill tone="muted">{a.screening_status === 'waiting' ? 'Waiting for requirements' : 'Being screened'}</Pill>
                        )}
                    </li>
                ))}
            </ul>
            <ExplanationDialog
                applicationId={open?.id}
                title={open && `${open.name}: requirement by requirement`}
                onClose={() => setOpen(null)}
            />
        </>
    )
}

export default function JobScreeningPage({ id }) {
    const { isLoggedIn, isEmployer, isAdmin } = useSession()
    const [job, setJob] = useState(null)
    const [reqs, setReqs] = useState(null)
    const [apps, setApps] = useState(null)
    const [tab, setTab] = useState('applicants')
    const [error, setError] = useState(null)
    const [toast, setToast] = useState(null)
    const timer = useRef(null)

    const load = useCallback(async () => {
        try {
            const [j, r, a] = await Promise.all([api(`/jobs/${id}`), api(`/jobs/${id}/requirements`), api(`/jobs/${id}/applications`)])
            setJob(j)
            setReqs(r)
            setApps(a.items)
            if (r.status === 'pending' || a.items.some((x) => !x.scores)) timer.current = setTimeout(load, 3000)
        } catch (err) {
            setError(err.message)
        }
    }, [id])
    useEffect(() => {
        if (isLoggedIn && (isEmployer || isAdmin)) load()
        return () => clearTimeout(timer.current)
    }, [isLoggedIn, isEmployer, isAdmin, load])

    if (!isLoggedIn) return <LoginRequired message="Sign in as the employer to screen applicants." />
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
                title={job ? job.title : 'Screening'}
                subtitle="Applicants ranked by how much of the job's requirements their resume shows."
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
                    {tab === 'applicants' && <Applicants jobId={id} items={apps} />}
                    {tab === 'requirements' && (
                        <Requirements
                            jobId={id}
                            data={reqs}
                            onFrozen={(r) => {
                                setReqs(r)
                                load()
                            }}
                            notify={(severity, message) => setToast({ severity, message })}
                        />
                    )}
                </>
            )}
            <Toast toast={toast} onClose={() => setToast(null)} />
        </Page>
    )
}
