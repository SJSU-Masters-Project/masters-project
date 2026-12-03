import React, { useCallback, useEffect, useRef, useState } from 'react'
import { BadgeCheck, Eye, EyeOff, FileText, Info, Loader2, UserRoundPlus } from 'lucide-react'
import { api } from '../api'
import { useScreeningStatus } from '../screening'
import { Link } from '../router'
import { useSession } from '../session'
import { EmptyState, ErrorState, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, Toast } from '../ui'
import { licence } from '../screeningUi/Explanation'
import ProfileSuggestion from '../screeningUi/ProfileSuggestion'
import ui from '../ui.module.css'
import styles from './Screening.module.css'

const POLL_MS = 3000

// Terms in the resume that did not become skills on this page, shown so nothing is silently dropped.
const LEFT_OUT = ['skill_outside_esco', 'unresolvable']

// Adds the resume's skills to the profile as a chips section, replacing an earlier one with the same heading.
const HEADING = 'Skills from my resume'
async function addToProfile(skills) {
    let profile
    try {
        profile = await api('/profiles/me')
    } catch (err) {
        if (err.status !== 404) throw err
        profile = { sections: [] }
    }
    const labels = [...new Set(skills.map((s) => s.label))].slice(0, 100)
    const section = {
        heading: HEADING,
        visible: true,
        template: 'chips',
        data: [{ category: 'Found in my resume', skillsList: labels.map((skillName) => ({ skillName, proficiency: 3 })) }],
    }
    const sections = [...(profile.sections || []).filter((s) => s.heading !== HEADING), section]
    await api('/profiles/me', { method: profile.id ? 'PATCH' : 'PUT', body: { sections } })
    return labels.length
}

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

// One card per skill: the first mention, preferring a direct match over a resolved term.
function distinct(skills) {
    const by = new Map()
    for (const s of skills) {
        const cur = by.get(s.esco_uri)
        if (!cur) by.set(s.esco_uri, { ...s, mentions: 1 })
        else by.set(s.esco_uri, { ...(cur.source === 'resolved' && s.source === 'linked' ? s : cur), mentions: cur.mentions + 1 })
    }
    return [...by.values()]
}

function SkillCard({ skill, onToggle, busy }) {
    return (
        <li className={ui.card}>
            <div className={styles.skillHead}>
                <span className={styles.skillLabel}>{skill.label}</span>
                <button
                    type="button"
                    className="btn outlined small"
                    disabled={busy}
                    onClick={() => onToggle(skill)}
                    aria-label={`${skill.hidden ? 'Show again' : 'Hide'} ${skill.label}`}
                >
                    {skill.hidden ? <Eye size={14} aria-hidden="true" /> : <EyeOff size={14} aria-hidden="true" />}
                    {skill.hidden ? 'Show again' : 'Hide'}
                </button>
            </div>
            <Evidence sentence={skill.sentence} span={skill.span} />
            {skill.mentions > 1 && <p className={ui.hint}>Mentioned {skill.mentions} times in the resume</p>}
            {skill.passage_url && (
                <p className={styles.evidence}>
                    Explained by{' '}
                    <a href={skill.passage_url} target="_blank" rel="noreferrer">
                        {skill.passage_title}
                    </a>{' '}
                    on Wikipedia{licence(skill.passage_licence)}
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
    const [toast, setToast] = useState(null)
    const [saving, setSaving] = useState(false)
    const save = async () => {
        setSaving(true)
        try {
            const n = await addToProfile(data.skills.filter((s) => !s.hidden))
            setToast({ severity: 'success', message: `Added ${n} skills to your profile.` })
        } catch (err) {
            setToast({ severity: 'error', message: err.message || 'Could not update your profile.' })
        } finally {
            setSaving(false)
        }
    }

    const load = useCallback(async () => {
        clearTimeout(timer.current)
        setError(null)
        try {
            const body = await api('/me/skills')
            setData(body)
            if (body.state === 'pending' || body.state === 'processing' || (body.state === 'ready' && !body.resolved))
                timer.current = setTimeout(load, POLL_MS)
        } catch (err) {
            setError(err.message || 'Unable to load your skills. Please try again later.')
        }
    }, [])

    // Hiding a skill leaves it out of the profile and of every application's coverage; showing it again undoes that.
    const [toggling, setToggling] = useState(null)
    const toggleHidden = async (skill) => {
        setToggling(skill.esco_uri)
        try {
            await api('/me/skills/corrections', { method: skill.hidden ? 'DELETE' : 'POST', body: { esco_uri: skill.esco_uri } })
            await load()
        } catch (err) {
            setToast({ severity: 'error', message: err.message || 'That did not work. Please try again.' })
        } finally {
            setToggling(null)
        }
    }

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
        const shown = distinct(data.skills.filter((s) => !s.hidden))
        const hidden = distinct(data.skills.filter((s) => s.hidden))
        const card = (s) => <SkillCard key={s.esco_uri} skill={s} onToggle={toggleHidden} busy={toggling === s.esco_uri} />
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
                        <div className={styles.statValue}>{shown.length}</div>
                        <div className={styles.statLabel}>skills found</div>
                    </div>
                </div>
                {!data.resolved && (
                    <div className={styles.notice} role="status">
                        <Loader2 size={18} aria-hidden="true" style={{ flex: 'none', marginTop: 2 }} />
                        <span>Still checking {data.unlinked.length} more terms from your resume. This page updates by itself.</span>
                    </div>
                )}
                {data.resolved && shown.length > 0 && (
                    <div style={{ marginBottom: '1rem' }}>
                        <button type="button" className="btn contained" disabled={saving} onClick={save}>
                            <UserRoundPlus size={18} aria-hidden="true" /> Add these skills to my profile
                        </button>
                    </div>
                )}
                {shown.length > 0 ? (
                    <ul className={styles.skills}>{shown.map(card)}</ul>
                ) : (
                    <EmptyState>
                        {hidden.length ? 'You have hidden every skill we found.' : 'No skills were found in this resume.'}
                    </EmptyState>
                )}
                {hidden.length > 0 && (
                    <details className={styles.hiddenGroup}>
                        <summary>Hidden skills ({hidden.length})</summary>
                        <p className={ui.hint}>These are left out of your profile and of the requirement coverage on your applications.</p>
                        <ul className={styles.skills}>{hidden.map(card)}</ul>
                    </details>
                )}
                <ProfileSuggestion ready={Boolean(data.resolved)} onSaved={(message) => setToast({ severity: 'success', message })} />
                {data.resolved &&
                    (() => {
                        const terms = [...new Set(data.unlinked.filter((u) => LEFT_OUT.includes(u.outcome)).map((u) => u.span))]
                        return (
                            terms.length > 0 && (
                                <>
                                    <h2 className={styles.sectionTitle}>Other terms we could not confirm as skills</h2>
                                    <p className={ui.hint}>Add any that matter to your profile yourself.</p>
                                    <div className={styles.terms}>
                                        {terms.map((term) => (
                                            <Pill key={term} tone="muted">
                                                {term}
                                            </Pill>
                                        ))}
                                    </div>
                                </>
                            )
                        )
                    })()}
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
            <Toast toast={toast} onClose={() => setToast(null)} />
        </Page>
    )
}
