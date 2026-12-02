import React, { useCallback, useEffect, useRef, useState } from 'react'
import { BadgeCheck, FileText, Info, Loader2 } from 'lucide-react'
import { api } from '../api'
import { useScreeningStatus } from '../screening'
import { Link } from '../router'
import { useSession } from '../session'
import { EmptyState, ErrorState, LoginRequired, Page, PageHeader, Pill, SkeletonGrid } from '../ui'
import ui from '../ui.module.css'
import styles from './Screening.module.css'

const POLL_MS = 3000

// The sentence with the skill's words highlighted where they appear.
function Evidence({ sentence, span }) {
    const at = sentence.indexOf(span)
    if (at < 0) return <p className={styles.evidence}>“{sentence}”</p>
    return (
        <p className={styles.evidence}>
            “{sentence.slice(0, at)}
            <mark className={styles.mark}>{span}</mark>
            {sentence.slice(at + span.length)}”
        </p>
    )
}

function SkillCard({ skill }) {
    return (
        <li className={ui.card}>
            <div className={styles.skillHead}>
                <span className={styles.skillLabel}>{skill.label}</span>
                <Pill tone={skill.source === 'resolved' ? 'warning' : 'success'}>
                    {skill.source === 'resolved' ? 'Resolved' : 'Matched'}
                </Pill>
            </div>
            <Evidence sentence={skill.sentence} span={skill.span} />
            {skill.passage_url && (
                <p className={styles.evidence}>
                    Source:{' '}
                    <a href={skill.passage_url} target="_blank" rel="noreferrer">
                        {skill.passage_title}
                    </a>{' '}
                    (Wikipedia, CC BY-SA 4.0)
                </p>
            )}
        </li>
    )
}

export default function SkillsPage({ notFound = null }) {
    const { isLoggedIn, isCandidate } = useSession()
    const screening = useScreeningStatus(isCandidate)
    const [data, setData] = useState(null)
    const [error, setError] = useState(null)
    const timer = useRef(null)

    const load = useCallback(async () => {
        setError(null)
        try {
            const body = await api('/me/skills')
            setData(body)
            if (body.state === 'pending' || body.state === 'processing') timer.current = setTimeout(load, POLL_MS)
        } catch (err) {
            setError(err.message || 'Unable to load your skills. Please try again later.')
        }
    }, [])

    useEffect(() => {
        if (isLoggedIn && isCandidate && screening.enabled) load()
        return () => clearTimeout(timer.current)
    }, [isLoggedIn, isCandidate, screening.enabled, load])

    const header = (
        <PageHeader icon={BadgeCheck} title="Skills we found" subtitle="Read from your resume, each with the sentence it came from." />
    )

    if (!isLoggedIn)
        return (
            <Page>
                {header}
                <LoginRequired message="Log in to see the skills in your resume." />
            </Page>
        )
    if (screening.loaded && !screening.enabled) return notFound
    if (error)
        return (
            <Page>
                {header}
                <ErrorState message={error} onRetry={load} />
            </Page>
        )
    if (!data)
        return (
            <Page>
                {header}
                <SkeletonGrid count={6} height={120} />
            </Page>
        )

    const resumeLink = (
        <Link to="/resumes" className="btn contained">
            <FileText size={18} aria-hidden="true" /> Go to resumes
        </Link>
    )
    let body
    if (data.state === 'no_resume') {
        body = <EmptyState action={resumeLink}>Upload a resume and we will read the skills it shows.</EmptyState>
    } else if (data.state === 'pending' || data.state === 'processing') {
        body = (
            <EmptyState icon={Loader2}>
                Reading <strong>{data.resume.filename}</strong>. This takes a few seconds; the page updates by itself.
            </EmptyState>
        )
    } else if (data.state === 'empty') {
        body = (
            <EmptyState action={resumeLink}>
                We could not find any text in <strong>{data.resume.filename}</strong>. If it is a scanned image, please upload a PDF or Word
                file with selectable text.
            </EmptyState>
        )
    } else if (data.state === 'failed') {
        body = (
            <EmptyState action={resumeLink}>
                We could not read <strong>{data.resume.filename}</strong>: {data.resume.text_failure || 'the file could not be opened'}.
            </EmptyState>
        )
    } else {
        body = (
            <>
                {data.resume.language_flag === 'not_english' && (
                    <div className={styles.notice} role="note">
                        <Info size={18} aria-hidden="true" style={{ flex: 'none', marginTop: 2 }} />
                        <span>
                            This resume does not look like it is in English. The skill reader works in English, so this list may be
                            incomplete.
                        </span>
                    </div>
                )}
                <div className={styles.summary}>
                    <div className={styles.stat}>
                        <div className={styles.statValue}>{data.skills.length}</div>
                        <div className={styles.statLabel}>skills found</div>
                    </div>
                    <div className={styles.stat}>
                        <div className={styles.statValue}>{data.unlinked.length}</div>
                        <div className={styles.statLabel}>terms not yet recognised</div>
                    </div>
                </div>
                {data.skills.length > 0 ? (
                    <ul className={styles.skills}>
                        {data.skills.map((s, i) => (
                            <SkillCard key={`${s.esco_uri}-${i}`} skill={s} />
                        ))}
                    </ul>
                ) : (
                    <EmptyState>No skills were found in this resume.</EmptyState>
                )}
                {data.unlinked.length > 0 && (
                    <>
                        <h2 className={styles.sectionTitle}>Terms we did not recognise</h2>
                        <div className={styles.terms}>
                            {[...new Set(data.unlinked.map((u) => u.span))].map((term) => (
                                <Pill key={term} tone="muted">
                                    {term}
                                </Pill>
                            ))}
                        </div>
                    </>
                )}
            </>
        )
    }
    return (
        <Page>
            {header}
            {data.resume && (
                <p className={styles.evidence} style={{ marginBottom: '1rem' }}>
                    From <strong>{data.resume.filename}</strong>
                </p>
            )}
            {body}
        </Page>
    )
}
