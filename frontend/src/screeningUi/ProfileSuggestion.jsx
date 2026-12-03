import React, { useEffect, useState } from 'react'
import { UserRoundPlus } from 'lucide-react'
import { api } from '../api'
import { detailLines } from '../format'
import { FormError, cx } from '../ui'
import ui from '../ui.module.css'
import styles from '../pages/Screening.module.css'

// The profile contract's academic statuses, in plain words.
const STATUSES = [
    ['enrolled', 'Still studying'],
    ['graduated', 'Graduated'],
    ['withdrawn', 'Left before finishing'],
    ['unknown', 'Not sure'],
]

const span = (a, b) => [a, b].filter(Boolean).join(' to ')

// One row per field the resume gave, each with what it adds to the profile.
function rows(s) {
    const out = []
    const p = s.personal || {}
    if (p.fullName) out.push({ id: 'name', label: 'Name', value: p.fullName, personal: { fullName: p.fullName } })
    if (p.phone) out.push({ id: 'phone', label: 'Phone', value: p.phone, personal: { phone: p.phone } })
    if (p.location) out.push({ id: 'location', label: 'Location', value: p.location, personal: { location: p.location } })
    const c = s.career || {}
    if (c.headline) out.push({ id: 'headline', label: 'Headline', value: c.headline, career: { headline: c.headline } })
    ;(c.experience || []).forEach((e, i) =>
        out.push({
            id: `exp${i}`,
            label: 'Experience',
            value: [[e.title, e.company].filter(Boolean).join(' at '), span(e.startDate, e.current ? 'now' : e.endDate)]
                .filter(Boolean)
                .join(', '),
            experience: e,
        })
    )
    ;(c.projects || []).forEach((pr, i) => out.push({ id: `proj${i}`, label: 'Project', value: pr.name, project: pr }))
    ;(s.academic || []).forEach((a, i) =>
        out.push({
            id: `edu${i}`,
            label: 'Education',
            value: [[a.program, a.institution].filter(Boolean).join(' at '), span(a.startDate, a.graduationDate)]
                .filter(Boolean)
                .join(', '),
            academic: a,
            incomplete: !a.institution || !a.program,
        })
    )
    return out
}

const appendNew = (list = [], items, max) => {
    const seen = new Set(list.map((x) => JSON.stringify(x)))
    return [...list, ...items.filter((x) => !seen.has(JSON.stringify(x)))].slice(0, max)
}

// Merges the ticked rows into the saved profile, the way the skills button does: read, merge, then
// PATCH (or PUT when there is no profile yet). Only the parts that change are sent.
async function merge(picked, statuses) {
    let profile = null
    try {
        profile = await api('/profiles/me')
    } catch (err) {
        if (err.status !== 404) throw err
    }
    const body = {}
    const personal = Object.assign({}, ...picked.filter((r) => r.personal).map((r) => r.personal))
    if (Object.keys(personal).length) {
        body.personal = { ...(profile?.personal || {}), ...personal }
        if (!body.personal.fullName) throw new Error('Tick your name as well, or add it on your profile first.')
    }
    const academic = picked.filter((r) => r.academic).map((r) => ({ ...r.academic, status: statuses[r.id] }))
    if (academic.length) body.academic = appendNew(profile?.academic, academic, 20)
    const headline = picked.find((r) => r.career)?.career
    const experience = picked.filter((r) => r.experience).map((r) => r.experience)
    const projects = picked.filter((r) => r.project).map((r) => r.project)
    if (headline || experience.length || projects.length) {
        const career = { skills: [], ...(profile?.career || {}), ...(headline || {}) }
        if (experience.length) career.experience = appendNew(career.experience, experience, 30)
        if (projects.length) career.projects = appendNew(career.projects, projects, 30)
        body.career = career
    }
    await api('/profiles/me', { method: profile ? 'PATCH' : 'PUT', body })
}

// `ready` turns true once the resume has been read in full; the suggestion is asked for then.
export default function ProfileSuggestion({ ready, onSaved }) {
    const [data, setData] = useState(null)
    const [ticked, setTicked] = useState({})
    const [statuses, setStatuses] = useState({})
    const [saving, setSaving] = useState(false)
    const [error, setError] = useState(null)
    useEffect(() => {
        if (!ready) return
        api('/me/profile-suggestion').then(
            (b) => {
                if (b?.state !== 'ready') return
                const list = rows(b.suggestion)
                setData(list)
                setTicked(Object.fromEntries(list.filter((r) => !r.academic).map((r) => [r.id, true])))
            },
            () => setData(null)
        )
    }, [ready])
    if (!data?.length) return null

    const picked = data.filter((r) => ticked[r.id])
    const needsStatus = picked.some((r) => r.academic && !statuses[r.id])
    const save = async () => {
        setSaving(true)
        setError(null)
        try {
            await merge(picked, statuses)
            setData(null)
            onSaved?.('Added to your profile.')
        } catch (err) {
            setError({ message: err.message || 'Could not update your profile.', lines: detailLines(err.details) })
        } finally {
            setSaving(false)
        }
    }

    return (
        <section className={cx(ui.card, styles.suggestion)}>
            <h2 className={styles.sectionTitle} style={{ marginTop: 0 }}>
                We read these details from your resume
            </h2>
            <p className={ui.hint}>Tick the ones you want on your profile. Nothing is added until you choose to.</p>
            <FormError message={error?.message} lines={error?.lines} />
            <ul className={styles.checkList}>
                {data.map((r) => (
                    <li key={r.id}>
                        <label className={styles.checkRow}>
                            <input
                                type="checkbox"
                                checked={Boolean(ticked[r.id])}
                                disabled={r.incomplete}
                                onChange={(e) => setTicked((t) => ({ ...t, [r.id]: e.target.checked }))}
                            />
                            <span>
                                <strong>{r.label}:</strong> {r.value}
                            </span>
                        </label>
                        {r.incomplete && <p className={ui.hint}>The school or program is missing; add this one on your profile page.</p>}
                        {r.academic && !r.incomplete && (
                            <select
                                className={cx(ui.select, styles.inlineSelect)}
                                aria-label={`Status of ${r.value}`}
                                value={statuses[r.id] || ''}
                                onChange={(e) => setStatuses((s) => ({ ...s, [r.id]: e.target.value }))}
                            >
                                <option value="">Choose a status</option>
                                {STATUSES.map(([v, l]) => (
                                    <option key={v} value={v}>
                                        {l}
                                    </option>
                                ))}
                            </select>
                        )}
                    </li>
                ))}
            </ul>
            {needsStatus && <p className={ui.hint}>Choose a status for each school you ticked.</p>}
            <button type="button" className="btn contained" disabled={saving || !picked.length || needsStatus} onClick={save}>
                <UserRoundPlus size={18} aria-hidden="true" /> Add to my profile
            </button>
        </section>
    )
}
