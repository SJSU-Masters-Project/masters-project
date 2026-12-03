import React, { useCallback, useEffect, useState } from 'react'
import { ShieldCheck } from 'lucide-react'
import { api } from '../api'
import { formatDate } from '../format'
import { useScreeningStatus } from '../screening'
import { useSession } from '../session'
import { EmptyState, ErrorState, Field, FormError, LoginRequired, Page, PageHeader, Pill, SkeletonGrid, Toast, cx } from '../ui'
import ui from '../ui.module.css'
import styles from './Screening.module.css'

// A list as a table; below 600px each row becomes a card with its column names beside the values.
function Table({ columns, rows, empty }) {
    if (!rows.length) return <EmptyState>{empty}</EmptyState>
    return (
        <table className={styles.table}>
            <thead>
                <tr>
                    {columns.map(([label]) => (
                        <th key={label} scope="col">
                            {label}
                        </th>
                    ))}
                </tr>
            </thead>
            <tbody>
                {rows.map((row) => (
                    <tr key={row.id ?? row.version}>
                        {columns.map(([label, cell]) => (
                            <td key={label} data-label={label}>
                                {cell(row)}
                            </td>
                        ))}
                    </tr>
                ))}
            </tbody>
        </table>
    )
}

function versionState(v) {
    if (v.active) return <Pill tone="success">In use since {formatDate(v.activated_at)}</Pill>
    if (v.retired_at) return <Pill tone="muted">Retired {formatDate(v.retired_at)}</Pill>
    if (v.activation_requested) return <Pill tone="warning">Activation requested</Pill>
    return <Pill tone="muted">Not in use</Pill>
}

const SCOPES = [
    ['user', 'Account'],
    ['application', 'Application'],
]

export default function AdminPage({ notFound = null }) {
    const { isLoggedIn, isAdmin } = useSession()
    const screening = useScreeningStatus(isAdmin)
    const [data, setData] = useState(null)
    const [error, setError] = useState(null)
    const [busy, setBusy] = useState(null)
    const [activation, setActivation] = useState(null) // { message, lines } for the last refused activation
    const [hold, setHold] = useState({ scope: 'user', target_id: '', reason: '' })
    const [holdError, setHoldError] = useState(null)
    const [toast, setToast] = useState(null)
    const closeToast = useCallback(() => setToast(null), [])

    const load = useCallback(async () => {
        try {
            const [tasks, versions, holds] = await Promise.all([
                api('/admin/tasks', { params: { status: 'dead' } }),
                api('/admin/pipeline-versions'),
                api('/admin/legal-holds'),
            ])
            setData({ tasks: tasks.items, versions: versions.items, holds: holds.items })
            setError(null)
        } catch (err) {
            setError(err.message || 'Unable to load this page.')
        }
    }, [])
    useEffect(() => {
        if (isLoggedIn && isAdmin && screening.enabled) load()
    }, [isLoggedIn, isAdmin, screening.enabled, load])

    // Runs one admin action, then reloads the lists. Returns the error, if any, for the caller to show.
    const run = async (key, path, options, done) => {
        setBusy(key)
        try {
            await api(path, options)
            setToast({ severity: 'success', message: done })
            await load()
            return null
        } catch (err) {
            return err
        } finally {
            setBusy(null)
        }
    }

    const activate = async (v) => {
        setActivation(null)
        const err = await run(
            v.version,
            `/admin/pipeline-versions/${encodeURIComponent(v.version)}/activate`,
            { method: 'POST' },
            'Activation requested.'
        )
        if (err?.code === 'reports_missing')
            setActivation({ message: `Version ${v.version} has not passed these checks:`, lines: err.details.missing || [] })
        else if (err) setActivation({ message: err.message })
    }

    const placeHold = async (event) => {
        event.preventDefault()
        setHoldError(null)
        const body = { scope: hold.scope, target_id: hold.target_id.trim(), reason: hold.reason.trim() }
        const err = await run('hold', '/admin/legal-holds', { method: 'POST', body }, 'Hold placed.')
        if (err) setHoldError(err.message)
        else setHold({ scope: 'user', target_id: '', reason: '' })
    }

    const plain = async (key, path, method, done) => {
        const err = await run(key, path, { method }, done)
        if (err) setToast({ severity: 'error', message: err.message })
    }

    if (!isLoggedIn) return <LoginRequired message="Sign in as an administrator." />
    if (!isAdmin || (screening.loaded && !screening.enabled)) return notFound

    return (
        <Page>
            <PageHeader icon={ShieldCheck} title="Admin" subtitle="Background work that failed, reading versions and legal holds." />
            {error && <ErrorState message={error} onRetry={load} />}
            {!data && !error && <SkeletonGrid count={3} height={120} />}
            {data && (
                <>
                    <h2 className={styles.sectionTitle}>Failed background work</h2>
                    <Table
                        empty="Nothing has failed."
                        rows={data.tasks}
                        columns={[
                            ['Kind', (t) => t.kind],
                            ['Item', (t) => <code className={styles.code}>{t.key}</code>],
                            ['Attempts', (t) => t.attempts],
                            ['Version', (t) => t.pipeline_version || 'None'],
                            ['Last error', (t) => t.last_error || 'None'],
                            ['Updated', (t) => formatDate(t.updated_at)],
                            [
                                '',
                                (t) => (
                                    <button
                                        type="button"
                                        className="btn outlined small"
                                        disabled={busy === t.id}
                                        onClick={() => plain(t.id, `/admin/tasks/${t.id}/requeue`, 'POST', 'Queued again.')}
                                    >
                                        Retry
                                    </button>
                                ),
                            ],
                        ]}
                    />

                    <h2 className={styles.sectionTitle}>Versions</h2>
                    <FormError message={activation?.message} lines={activation?.lines} />
                    <Table
                        empty="No versions yet."
                        rows={data.versions}
                        columns={[
                            ['Version', (v) => <code className={styles.code}>{v.version}</code>],
                            ['Beyond stated skills', (v) => (v.agents ? 'Yes' : 'No')],
                            ['State', versionState],
                            ['Re-checked', (v) => formatDate(v.reprocessed_at) || 'Not yet'],
                            ['Missing checks', (v) => (v.missing_reports?.length ? v.missing_reports.join(', ') : 'None')],
                            [
                                '',
                                (v) =>
                                    !v.active &&
                                    !v.retired_at && (
                                        <button
                                            type="button"
                                            className="btn outlined small"
                                            disabled={busy === v.version}
                                            onClick={() => activate(v)}
                                        >
                                            Request activation
                                        </button>
                                    ),
                            ],
                        ]}
                    />

                    <h2 className={styles.sectionTitle}>Legal holds</h2>
                    <p className={ui.hint}>While a hold is in place, the account or application it covers is kept and not deleted.</p>
                    <Table
                        empty="No holds in place."
                        rows={data.holds}
                        columns={[
                            ['Covers', (h) => SCOPES.find(([v]) => v === h.scope)?.[1] || h.scope],
                            ['Id', (h) => <code className={styles.code}>{h.target_id}</code>],
                            ['Reason', (h) => h.reason],
                            ['Placed', (h) => formatDate(h.placed_at)],
                            [
                                '',
                                (h) =>
                                    !h.released_at && (
                                        <button
                                            type="button"
                                            className="btn danger small"
                                            disabled={busy === h.id}
                                            onClick={() => plain(h.id, `/admin/legal-holds/${h.id}`, 'DELETE', 'Hold released.')}
                                        >
                                            Release
                                        </button>
                                    ),
                            ],
                        ]}
                    />
                    <form className={cx(ui.card, styles.holdForm)} onSubmit={placeHold}>
                        <h3 className={styles.sectionTitle} style={{ marginTop: 0 }}>
                            Place a hold
                        </h3>
                        <FormError message={holdError} />
                        <div className={ui.formRow}>
                            <Field label="Covers" htmlFor="hold-scope">
                                <select
                                    id="hold-scope"
                                    className={ui.select}
                                    value={hold.scope}
                                    onChange={(e) => setHold((h) => ({ ...h, scope: e.target.value }))}
                                >
                                    {SCOPES.map(([v, l]) => (
                                        <option key={v} value={v}>
                                            {l}
                                        </option>
                                    ))}
                                </select>
                            </Field>
                            <Field label={hold.scope === 'user' ? 'Account id' : 'Application id'} htmlFor="hold-target">
                                <input
                                    id="hold-target"
                                    className={ui.input}
                                    value={hold.target_id}
                                    onChange={(e) => setHold((h) => ({ ...h, target_id: e.target.value }))}
                                    required
                                />
                            </Field>
                        </div>
                        <Field label="Reason" htmlFor="hold-reason">
                            <textarea
                                id="hold-reason"
                                className={ui.textarea}
                                value={hold.reason}
                                onChange={(e) => setHold((h) => ({ ...h, reason: e.target.value }))}
                                required
                            />
                        </Field>
                        <button
                            type="submit"
                            className="btn contained"
                            disabled={busy === 'hold' || !hold.target_id.trim() || !hold.reason.trim()}
                        >
                            Place hold
                        </button>
                    </form>
                </>
            )}
            <Toast toast={toast} onClose={closeToast} />
        </Page>
    )
}
