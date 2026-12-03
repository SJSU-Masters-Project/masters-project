import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ClipboardList } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { Link } from '../router'
import { useScreeningStatus } from '../screening'
import { useSession } from '../session'
import { Dialog, EmptyState, ErrorState, Field, FormError, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, Toast, cx } from '../ui'
import ui from '../ui.module.css'
import {
    CoverageBar,
    EvidenceNotice,
    ExplanationDialog,
    NOT_ENGLISH,
    ReviewRequests,
    isBusy,
    pct,
    screeningPill,
} from '../screeningUi/Explanation'
import styles from './Screening.module.css'

// The company's status, as the candidate reads it.
const STATUS = {
    new: { label: 'Sent', tone: 'muted' },
    reviewing: { label: 'Being reviewed', tone: undefined },
    shortlisted: { label: 'Shortlisted', tone: 'success' },
    declined: { label: 'Not selected', tone: 'warning' },
    hired: { label: 'Hired', tone: 'success' },
    withdrawn: { label: 'Withdrawn', tone: 'muted' },
}

function ReviewDialog({ app, onClose, notify }) {
    const [message, setMessage] = useState('')
    const [busy, setBusy] = useState(false)
    const [error, setError] = useState(null)
    const [sent, setSent] = useState(0)
    useEffect(() => {
        setMessage('')
        setError(null)
    }, [app])
    const send = async () => {
        setBusy(true)
        setError(null)
        try {
            await api(`/applications/${app.id}/review-requests`, { method: 'POST', body: { message: message.trim() } })
            setMessage('')
            setSent((n) => n + 1)
            notify('success', 'Your request was sent to the company.')
        } catch (err) {
            setError(err.message)
        } finally {
            setBusy(false)
        }
    }
    return (
        <Dialog
            open={Boolean(app)}
            title="Ask for a review"
            onClose={onClose}
            maxWidth={620}
            actions={
                <>
                    <button type="button" className="btn outlined" onClick={onClose}>
                        Close
                    </button>
                    <button type="button" className="btn contained" disabled={busy || !message.trim()} onClick={send}>
                        Send
                    </button>
                </>
            }
        >
            <p className={ui.hint}>
                If the requirement coverage misses something you can do, tell the company. A person at the company reads and answers it.
            </p>
            <FormError message={error} />
            <Field label="Your message" htmlFor="review-message">
                <textarea
                    id="review-message"
                    className={ui.textarea}
                    maxLength={2000}
                    value={message}
                    onChange={(e) => setMessage(e.target.value)}
                />
            </Field>
            {app && <ReviewRequests applicationId={app.id} refreshKey={sent} />}
        </Dialog>
    )
}

export default function ApplicationsPage({ notFound = null }) {
    const { isLoggedIn, isCandidate } = useSession()
    const screening = useScreeningStatus(isCandidate)
    const [data, setData] = useState(null)
    const [error, setError] = useState(null)
    const [open, setOpen] = useState(null)
    const [review, setReview] = useState(null)
    const [withdraw, setWithdraw] = useState(null)
    const [busy, setBusy] = useState(false)
    const [toast, setToast] = useState(null)
    const timer = useRef(null)
    const notify = (severity, message) => setToast({ severity, message })
    const closeToast = useCallback(() => setToast(null), [])

    const load = useCallback(async () => {
        clearTimeout(timer.current)
        try {
            const body = await api('/me/applications')
            setData(body)
            setError(null)
            if (body.items.some(isBusy)) timer.current = setTimeout(load, 3000)
        } catch (err) {
            setError(err.message || 'Unable to load your applications.')
        }
    }, [])
    useEffect(() => {
        if (isLoggedIn && isCandidate && screening.enabled) load()
        return () => clearTimeout(timer.current)
    }, [isLoggedIn, isCandidate, screening.enabled, load])

    const confirmWithdraw = async () => {
        setBusy(true)
        try {
            await api(`/applications/${withdraw.id}`, { method: 'PATCH', body: { status: 'withdrawn' } })
            notify('success', 'Application withdrawn.')
            setWithdraw(null)
            load()
        } catch (err) {
            notify('error', err.message)
        } finally {
            setBusy(false)
        }
    }

    if (!isLoggedIn) return <LoginRequired message="Sign in to see your applications." />
    if (screening.loaded && !screening.enabled) return notFound
    return (
        <Page>
            <PageHeader
                icon={ClipboardList}
                title="My applications"
                subtitle="How much of each job's requirements your resume shows, and why. Nobody is turned down by this number."
            />
            {error && <ErrorState message={error} onRetry={load} />}
            {!data && !error && <SkeletonGrid count={2} height={90} />}
            {data && data.items.length === 0 && (
                <EmptyState
                    action={
                        <Link to="/jobs" className="btn contained">
                            Browse jobs
                        </Link>
                    }
                >
                    You have not applied to any jobs yet.
                </EmptyState>
            )}
            {data && data.items.length > 0 && (
                <>
                    <EvidenceNotice />
                    <ul className={styles.reqList}>
                        {data.items.map((a) => {
                            const state = screeningPill(a)
                            const status = STATUS[a.status] || { label: a.status, tone: 'muted' }
                            const active = a.status !== 'withdrawn'
                            return (
                                <li key={a.id} className={cx(ui.card, styles.applicant)}>
                                    <div className={styles.applicantInfo}>
                                        <Link to={`/jobs/${a.job_id}`} className={styles.skillLabel}>
                                            {a.job_title}
                                        </Link>
                                        <div className={ui.hint}>Applied {formatDate(a.applied_at)}</div>
                                        <div className={styles.pills}>
                                            <Pill tone={status.tone}>{status.label}</Pill>
                                            {state && <Pill tone={state.tone}>{state.label}</Pill>}
                                            {a.language_flag === 'not_english' && <Pill tone="warning">{NOT_ENGLISH}</Pill>}
                                        </div>
                                    </div>
                                    {a.scores && (
                                        <div className={styles.coverage}>
                                            <CoverageBar value={a.scores.final} base={a.scores.base} />
                                            <strong>{pct(a.scores.final)}</strong>
                                        </div>
                                    )}
                                    <div className={styles.rowActions}>
                                        {a.scores && (
                                            <button type="button" className="btn outlined small" onClick={() => setOpen(a)}>
                                                Why
                                            </button>
                                        )}
                                        {active && (
                                            <button type="button" className="btn outlined small" onClick={() => setReview(a)}>
                                                Ask for a review
                                            </button>
                                        )}
                                        {active && (
                                            <button type="button" className="btn danger small" onClick={() => setWithdraw(a)}>
                                                Withdraw
                                            </button>
                                        )}
                                    </div>
                                </li>
                            )
                        })}
                    </ul>
                </>
            )}
            <ExplanationDialog
                applicationId={open?.id}
                title={open && `${open.job_title}: requirement by requirement`}
                onClose={() => setOpen(null)}
            />
            <ReviewDialog app={review} onClose={() => setReview(null)} notify={notify} />
            <Dialog
                open={Boolean(withdraw)}
                title="Withdraw this application?"
                onClose={() => !busy && setWithdraw(null)}
                actions={
                    <>
                        <button type="button" className="btn outlined" disabled={busy} onClick={() => setWithdraw(null)}>
                            Keep it
                        </button>
                        <button type="button" className="btn danger" disabled={busy} onClick={confirmWithdraw}>
                            Withdraw
                        </button>
                    </>
                }
            >
                <p>
                    {withdraw?.job_title}: the company stops seeing your details and resume. You cannot undo this, but you can apply to
                    other jobs.
                </p>
            </Dialog>
            <Toast toast={toast} onClose={closeToast} />
        </Page>
    )
}
