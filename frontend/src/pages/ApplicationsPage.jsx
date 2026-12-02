import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ClipboardList } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { Link } from '../router'
import { useSession } from '../session'
import { EmptyState, ErrorState, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, cx } from '../ui'
import ui from '../ui.module.css'
import { CoverageBar, ExplanationDialog, pct } from '../screeningUi/Explanation'
import styles from './Screening.module.css'

export default function ApplicationsPage() {
    const { isLoggedIn, isCandidate } = useSession()
    const [data, setData] = useState(null)
    const [error, setError] = useState(null)
    const [open, setOpen] = useState(null)
    const timer = useRef(null)

    const load = useCallback(async () => {
        try {
            const body = await api('/me/applications')
            setData(body)
            if (body.items.some((a) => a.screening_status !== 'screened')) timer.current = setTimeout(load, 3000)
        } catch (err) {
            setError(err.message || 'Unable to load your applications.')
        }
    }, [])
    useEffect(() => {
        if (isLoggedIn && isCandidate) load()
        return () => clearTimeout(timer.current)
    }, [isLoggedIn, isCandidate, load])

    if (!isLoggedIn) return <LoginRequired message="Sign in to see your applications." />
    return (
        <Page>
            <PageHeader
                icon={ClipboardList}
                title="My applications"
                subtitle="How much of each job's requirements your resume shows, and why."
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
                <ul className={styles.reqList}>
                    {data.items.map((a) => (
                        <li key={a.id} className={cx(ui.card, styles.applicant)}>
                            <div className={styles.applicantInfo}>
                                <Link to={`/jobs/${a.job_id}`} className={styles.skillLabel}>
                                    {a.job_title}
                                </Link>
                                <div className={ui.hint}>Applied {formatDate(a.applied_at)}</div>
                            </div>
                            {a.screening_status === 'screened' ? (
                                <>
                                    <CoverageBar value={a.scores.final} base={a.scores.base} />
                                    <strong>{pct(a.scores.final)}</strong>
                                    <button type="button" className="btn outlined small" onClick={() => setOpen(a)}>
                                        Why
                                    </button>
                                </>
                            ) : (
                                <Pill tone="muted">Being screened</Pill>
                            )}
                        </li>
                    ))}
                </ul>
            )}
            <ExplanationDialog
                applicationId={open?.id}
                title={open && `${open.job_title}: requirement by requirement`}
                onClose={() => setOpen(null)}
            />
        </Page>
    )
}
