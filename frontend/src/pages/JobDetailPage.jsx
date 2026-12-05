import React, { useCallback, useEffect, useState } from 'react'
import { ArrowLeft, MapPin, SearchX, Send } from 'lucide-react'
import { api } from '../api'
import { employmentLabel, formatDate, workModeLabel } from '../format'
import { Link } from '../router'
import { useScreeningStatus } from '../screening'
import { useSession } from '../session'
import { Dialog, EmptyState, ErrorState, Page, Pill, SkeletonGrid } from '../ui'
import ui from '../ui.module.css'
import styles from './Jobs.module.css'
import screeningStyles from './Screening.module.css'

export default function JobDetailPage({ id }) {
    const [job, setJob] = useState(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState(null)
    const [notFound, setNotFound] = useState(false)
    const { isCandidate } = useSession()
    const screening = useScreeningStatus(isCandidate)
    const [applied, setApplied] = useState(null) // null, 'applied', 'resume_required' or an error message
    const [notice, setNotice] = useState(false)
    const [applying, setApplying] = useState(false)
    // Applying is only possible after the notice below is accepted; the API checks the same flag.
    const apply = async () => {
        setApplying(true)
        try {
            await api(`/jobs/${encodeURIComponent(id)}/applications`, { method: 'POST', body: { notice_accepted: true } })
            setApplied('applied')
        } catch (err) {
            if (err.code === 'already_applied') setApplied('applied')
            else if (err.code === 'resume_required') setApplied('resume_required')
            else setApplied(err.message)
        } finally {
            setApplying(false)
            setNotice(false)
        }
    }

    const load = useCallback(async () => {
        setLoading(true)
        setError(null)
        setNotFound(false)
        try {
            setJob(await api(`/jobs/${encodeURIComponent(id)}`))
        } catch (err) {
            if (err.status === 404 || err.status === 400) setNotFound(true)
            else setError(err.message || 'Unable to load this job. Please try again later.')
        } finally {
            setLoading(false)
        }
    }, [id])

    useEffect(() => {
        load()
    }, [load])

    const back = (
        <Link to="/jobs" className={styles.back}>
            <ArrowLeft size={16} aria-hidden="true" /> All jobs
        </Link>
    )

    return (
        <Page>
            {back}
            {loading && <SkeletonGrid count={1} height={320} />}
            {!loading && error && <ErrorState message={error} onRetry={load} />}
            {!loading && notFound && (
                <EmptyState
                    icon={SearchX}
                    action={
                        <Link to="/jobs" className="btn outlined">
                            Browse jobs
                        </Link>
                    }
                >
                    This job is not available. It may have been closed or removed.
                </EmptyState>
            )}
            {!loading && job && (
                <article className={ui.card}>
                    <h1 className={styles.detailTitle}>{job.title}</h1>
                    <p className={styles.company}>{job.company.name}</p>
                    <p className={styles.meta}>
                        <MapPin size={14} aria-hidden="true" /> {job.location || 'Location not specified'}
                    </p>
                    <div className={styles.pills}>
                        <Pill>{employmentLabel(job.employment_type)}</Pill>
                        <Pill tone="muted">{workModeLabel(job.work_mode)}</Pill>
                        <Pill tone="muted">
                            {job.openings} {job.openings === 1 ? 'opening' : 'openings'}
                        </Pill>
                        {job.status !== 'open' && <Pill tone="warning">{job.status}</Pill>}
                    </div>

                    {screening.enabled && job.status === 'open' && (
                        <div style={{ marginTop: '1.25rem', display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap' }}>
                            {applied === 'applied' ? (
                                <>
                                    <Pill tone="success">Applied</Pill>
                                    <Link to="/applications">See how your resume covers this job</Link>
                                </>
                            ) : (
                                <button type="button" className="btn contained" onClick={() => setNotice(true)}>
                                    <Send size={16} aria-hidden="true" /> Apply with my resume
                                </button>
                            )}
                            {applied === 'resume_required' && (
                                <span className={ui.hint}>
                                    Upload a resume before applying. <Link to="/resumes">Go to resumes</Link>
                                </span>
                            )}
                            {applied && applied !== 'applied' && applied !== 'resume_required' && (
                                <span className={ui.hint}>{applied}</span>
                            )}
                        </div>
                    )}

                    <h2 className={ui.sectionTitle} style={{ marginTop: '1.5rem' }}>
                        Skills
                    </h2>
                    <div className={styles.skills} style={{ marginTop: 0 }}>
                        {job.skills.map((s) => (
                            <span key={s.name} className={s.required ? styles.skillReq : styles.skill}>
                                {s.name} · {s.required ? 'required' : 'optional'}
                            </span>
                        ))}
                    </div>

                    <h2 className={ui.sectionTitle} style={{ marginTop: '1.5rem' }}>
                        About the role
                    </h2>
                    <p className={styles.description}>{job.description}</p>
                    {job.published_at && <p className={ui.hint}>Posted {formatDate(job.published_at)}</p>}
                </article>
            )}
            <Dialog
                open={notice}
                title="Before you apply"
                onClose={() => !applying && setNotice(false)}
                maxWidth={620}
                actions={
                    <>
                        <button type="button" className="btn outlined" disabled={applying} onClick={() => setNotice(false)}>
                            Cancel
                        </button>
                        <button type="button" className="btn contained" disabled={applying} onClick={apply}>
                            I understand, apply
                        </button>
                    </>
                }
            >
                <ul className={screeningStyles.noticeList}>
                    <li>
                        Applying shares with {job?.company?.name || 'the company'} your public profile, your email and phone, the resume you
                        chose, and how much of the job's requirements your resume covers, with the sentences that show it.
                    </li>
                    <li>
                        Your resume is read automatically to list your skills and compare them with the job's requirements. Nobody is turned
                        down automatically: the comparison only helps the company order its list.
                    </li>
                    <li>The company sees your details until you withdraw, or until 180 days after the job closes.</li>
                    <li>Our staff may read applications to check the quality of this service.</li>
                </ul>
            </Dialog>
        </Page>
    )
}
