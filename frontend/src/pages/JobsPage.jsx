import React, { useCallback, useEffect, useRef, useState } from 'react'
import { BriefcaseBusiness, ExternalLink, MapPin, Search, SearchX } from 'lucide-react'
import { api } from '../api'
import { EMPLOYMENT_TYPES, WORK_MODES, employmentLabel, workModeLabel } from '../format'
import { Link } from '../router'
import { EmptyState, ErrorState, Page, PageHeader, Pill, SkeletonGrid, cx } from '../ui'
import ui from '../ui.module.css'
import styles from './Jobs.module.css'

const PAGE_SIZE = 12

// A job posted by an employer on this site: candidates apply here.
export function JobCard({ job }) {
    const shown = job.skills.slice(0, 4)
    return (
        <Link to={`/jobs/${job.id}`} className={cx(ui.card, ui.cardLink)}>
            <h2 className={styles.jobTitle}>{job.title}</h2>
            <p className={styles.company}>{job.company.name}</p>
            <p className={styles.meta}>
                <MapPin size={14} aria-hidden="true" /> {job.location || 'Location not specified'}
            </p>
            <div className={styles.pills}>
                <Pill tone="success">Apply here</Pill>
                <Pill>{employmentLabel(job.employment_type)}</Pill>
                <Pill tone="muted">{workModeLabel(job.work_mode)}</Pill>
                {job.openings > 1 && <Pill tone="muted">{job.openings} openings</Pill>}
            </div>
            {shown.length > 0 && (
                <div className={styles.skills}>
                    {shown.map((s) => (
                        <span key={s.name} className={s.required ? styles.skillReq : styles.skill}>
                            {s.name}
                        </span>
                    ))}
                    {job.skills.length > shown.length && <span className={styles.skill}>+{job.skills.length - shown.length}</span>}
                </div>
            )}
        </Link>
    )
}

// A job from a company's own careers page: the card opens that page, where the candidate applies.
export function ExternalJobCard({ job }) {
    return (
        <a href={job.apply_url} target="_blank" rel="noopener noreferrer" className={cx(ui.card, ui.cardLink)}>
            <h3 className={styles.jobTitle}>{job.title}</h3>
            <p className={styles.company}>{job.company_name}</p>
            <p className={styles.meta}>
                <MapPin size={14} aria-hidden="true" /> {job.location || 'Location not specified'}
            </p>
            <div className={styles.pills}>
                <Pill tone="muted">
                    <ExternalLink size={12} aria-hidden="true" className={styles.siteIcon} /> Company site
                </Pill>
                {job.employment_type && <Pill>{employmentLabel(job.employment_type)}</Pill>}
                {job.work_mode && <Pill tone="muted">{workModeLabel(job.work_mode)}</Pill>}
            </div>
            <span className={styles.srOnly}>(opens the company's site in a new tab)</span>
        </a>
    )
}

function Pager({ offset, total, onChange }) {
    return (
        <div className={styles.pager}>
            <span className={ui.hint}>
                {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}
            </span>
            <button
                type="button"
                className="btn outlined"
                disabled={offset === 0}
                onClick={() => onChange(Math.max(0, offset - PAGE_SIZE))}
            >
                Previous
            </button>
            <button
                type="button"
                className="btn outlined"
                disabled={offset + PAGE_SIZE >= total}
                onClick={() => onChange(offset + PAGE_SIZE)}
            >
                Next
            </button>
        </div>
    )
}

export default function JobsPage() {
    const [input, setInput] = useState('')
    const [q, setQ] = useState('')
    const [workMode, setWorkMode] = useState('')
    const [employmentType, setEmploymentType] = useState('')
    const [offset, setOffset] = useState(0)
    const [data, setData] = useState(null)
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState(null)
    const [extOffset, setExtOffset] = useState(0)
    const [ext, setExt] = useState(null) // null while loading, or when the listings are unavailable
    const [extLoading, setExtLoading] = useState(true)

    // Any filter change starts both lists from their first page.
    const resetPages = () => {
        setOffset(0)
        setExtOffset(0)
    }

    // Debounce the search box so each keystroke does not hit the API.
    useEffect(() => {
        const t = setTimeout(() => {
            setQ(input.trim())
            resetPages()
        }, 300)
        return () => clearTimeout(t)
    }, [input])

    // Only the newest request of each list may update the page, so a slow earlier answer
    // cannot replace the results for the filters now on screen.
    const latest = useRef({ jobs: 0, ext: 0 })

    const load = useCallback(async () => {
        const id = ++latest.current.jobs
        setLoading(true)
        setError(null)
        try {
            const res = await api('/jobs', {
                params: { q, work_mode: workMode, employment_type: employmentType, limit: PAGE_SIZE, offset },
            })
            if (id === latest.current.jobs) setData(res)
        } catch (err) {
            if (id === latest.current.jobs) setError(err.message || 'Unable to load jobs. Please try again later.')
        } finally {
            if (id === latest.current.jobs) setLoading(false)
        }
    }, [q, workMode, employmentType, offset])

    // Listings from company career sites are extra: if they fail to load, the section is just hidden.
    const loadExt = useCallback(async () => {
        const id = ++latest.current.ext
        setExtLoading(true)
        try {
            const res = await api('/external-jobs', {
                params: { q, work_mode: workMode, employment_type: employmentType, limit: PAGE_SIZE, offset: extOffset },
            })
            if (id === latest.current.ext) setExt(res)
        } catch {
            if (id === latest.current.ext) setExt(null)
        } finally {
            if (id === latest.current.ext) setExtLoading(false)
        }
    }, [q, workMode, employmentType, extOffset])

    useEffect(() => {
        load()
    }, [load])

    useEffect(() => {
        loadExt()
    }, [loadExt])

    const filtered = Boolean(q || workMode || employmentType)
    const total = data?.total || 0
    const items = data?.items || []
    const extTotal = ext?.total || 0
    const extItems = ext?.items || []
    const showExt = extTotal > 0

    return (
        <Page>
            <PageHeader
                icon={BriefcaseBusiness}
                title="Jobs"
                subtitle="Browse roles from companies hiring through myAcademic Careers, plus openings from company career sites."
            />

            <div className={styles.filters}>
                <div className={styles.searchWrap}>
                    <Search size={16} aria-hidden="true" />
                    <input
                        className={styles.search}
                        type="search"
                        value={input}
                        onChange={(e) => setInput(e.target.value)}
                        placeholder="Search by title, company or keyword"
                        aria-label="Search jobs"
                    />
                </div>
                <select
                    className={ui.select}
                    value={workMode}
                    onChange={(e) => {
                        setWorkMode(e.target.value)
                        resetPages()
                    }}
                    aria-label="Work mode"
                >
                    <option value="">Any work mode</option>
                    {WORK_MODES.map((m) => (
                        <option key={m.value} value={m.value}>
                            {m.label}
                        </option>
                    ))}
                </select>
                <select
                    className={ui.select}
                    value={employmentType}
                    onChange={(e) => {
                        setEmploymentType(e.target.value)
                        resetPages()
                    }}
                    aria-label="Employment type"
                >
                    <option value="">Any type</option>
                    {EMPLOYMENT_TYPES.map((m) => (
                        <option key={m.value} value={m.value}>
                            {m.label}
                        </option>
                    ))}
                </select>
            </div>

            {showExt && (
                <div className={styles.sectionHead}>
                    <h2 className={styles.sectionTitle}>Jobs on myAcademic Careers</h2>
                    <p className={ui.hint}>Apply here with your profile and resume.</p>
                </div>
            )}
            {loading && <SkeletonGrid count={showExt ? 3 : 6} />}
            {!loading && error && <ErrorState message={error} onRetry={load} />}
            {!loading && !error && items.length === 0 && showExt && (
                <p className={styles.note}>
                    {filtered
                        ? 'No jobs posted here match your search.'
                        : 'No employers have posted jobs here yet. In the meantime, browse openings from company career sites below.'}
                </p>
            )}
            {!loading && !error && items.length === 0 && !showExt && !extLoading && (
                <EmptyState icon={SearchX}>
                    {filtered ? 'No jobs match your search. Try different filters.' : 'No open jobs yet. Check back soon.'}
                </EmptyState>
            )}
            {!loading && !error && items.length > 0 && (
                <>
                    <div className={ui.grid}>
                        {items.map((job) => (
                            <JobCard key={job.id} job={job} />
                        ))}
                    </div>
                    <Pager offset={offset} total={total} onChange={setOffset} />
                </>
            )}

            {showExt && (
                <section className={styles.externalSection} aria-labelledby="external-jobs-title">
                    <div className={styles.sectionHead}>
                        <h2 id="external-jobs-title" className={styles.sectionTitle}>
                            More jobs from company career sites
                        </h2>
                        <p className={ui.hint}>These roles are posted on each company's own careers page. You apply on their site.</p>
                    </div>
                    <div className={ui.grid}>
                        {extItems.map((job) => (
                            <ExternalJobCard key={job.id} job={job} />
                        ))}
                    </div>
                    <Pager offset={extOffset} total={extTotal} onChange={setExtOffset} />
                </section>
            )}
        </Page>
    )
}
