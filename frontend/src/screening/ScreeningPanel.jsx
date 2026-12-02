import React, { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import styles from './ScreeningPanel.module.css'

const POLL_MS = 5000
const CAPABILITY_MS = 30000
const configs = [
    ['B', 'B'],
    ['BU', 'B+U'],
    ['BT', 'B+T'],
    ['BTU', 'B+T+U'],
]
const origins = { B: 'Direct', U: 'Resolved', T_base: 'Inferred (base context)', T_both: 'Inferred (combined context)' }
const configOrigins = { B: ['B'], BU: ['B', 'U'], BT: ['B', 'T_base'], BTU: ['B', 'U', 'T_base', 'T_both'] }
const display = (value) => (typeof value === 'string' && value ? value.replaceAll('_', ' ') : 'unavailable')
const number = (value) => (typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—')
const creditNumber = new Intl.NumberFormat('en', { maximumFractionDigits: 4 })
const stageNames = { B: 'Direct skill matching', U: 'Term resolution', T_base: 'Transfer inference', T_both: 'Combined inference' }
const stageReasons = {
    llm_and_knowledge_unavailable: 'The language model and Wikipedia index were unavailable.',
    llm_endpoint_unconfigured: 'The language model was unavailable.',
    knowledge_db_unconfigured: 'The Wikipedia index was unavailable.',
    stage_u_unavailable: 'Term resolution did not finish.',
    max_calls_per_run_exceeded: 'This run reached its language-model call limit before scoring every configuration.',
}
const stageReason = (reason) => stageReasons[reason] ?? display(reason)
const activeStatuses = ['requested', 'running']
const resultStatuses = ['done', 'partial']
const visibleRun = (value) => (resultStatuses.includes(value.status) ? value : { ...value, result: null })

function belongsToPair(value, jobId, candidateId) {
    return (
        value?.run_id &&
        value.job_id === jobId &&
        value.candidate_id === candidateId &&
        (!value.result || value.result.execution_mode === value.execution_mode)
    )
}

function SourceQuote({ source }) {
    if (!source || typeof source.quote !== 'string' || !source.quote) return null
    return (
        <blockquote className={styles.quote}>
            <span>
                {source.source_kind === 'resume' ? 'Résumé' : 'Job posting'}
                {Number.isInteger(source.start) && Number.isInteger(source.end) && ` · character offsets [${source.start}, ${source.end})`}
                {': '}
            </span>
            <q>{source.quote}</q>
        </blockquote>
    )
}

function KnowledgeReference({ citation }) {
    if (!citation?.title) return null
    return (
        <p className={styles.hint}>
            Wikipedia reference ·{' '}
            {Number.isSafeInteger(citation.revision) && citation.revision > 0 ? (
                <a href={`https://en.wikipedia.org/w/index.php?oldid=${citation.revision}`} target="_blank" rel="noreferrer">
                    {citation.title}
                </a>
            ) : (
                citation.title
            )}
        </p>
    )
}

function RequirementEvidence({ requirement, quotes, skillEvidence, children }) {
    return (
        <details className={styles.disclosure}>
            <summary>
                <strong>{requirement.label || 'Requirement'}</strong> · {children}
            </summary>
            {(requirement.source_mentions || []).map((quote, index) => (
                <SourceQuote key={index} source={quote} />
            ))}
            {quotes.map((item) => {
                const support = item.supporting_uri && skillEvidence?.get(item.supporting_uri)
                const reference = item.knowledge_citation ?? (item.origin === 'T_both' ? support?.knowledge_citation : null)
                return (
                    <div key={item.evidence_id}>
                        <small className={styles.hint}>{origins[item.origin]}</small>
                        <SourceQuote source={item.source} />
                        {item.origin === 'T_both' && support?.origin === 'U' && (
                            <p className={styles.hint}>
                                Term used for this transfer · <q>{support.source.quote}</q>
                            </p>
                        )}
                        <KnowledgeReference citation={reference} />
                    </div>
                )
            })}
            {quotes.length === 0 && <p className={styles.hint}>No supporting excerpt supplied.</p>}
        </details>
    )
}

function AuditEvidence({ items, labels }) {
    return items.map((item, index) => (
        <div className={styles.evidence} key={item.evidence_id || index}>
            <strong>{origins[item.origin] || display(item.origin)}</strong> · {display(item.status)}
            {item.uri ? ` · ${labels.get(item.uri) || item.uri}` : ''}
            {item.credit > 0 ? ` · Evidence credit ${creditNumber.format(item.credit)}` : ''}
            {item.relation ? ` · Relation ${item.relation}` : ''}
            {item.status === 'accepted' && <SourceQuote source={item.source} />}
        </div>
    ))
}

function ScreeningResult({ result, partial }) {
    const requirements = Array.isArray(result.requirements) ? result.requirements : []
    const evidence = Array.isArray(result.evidence) ? result.evidence : []
    const contributions = Array.isArray(result.contributions) ? result.contributions : []
    const creditsByRequirement = new Map(contributions.map((item) => [item.requirement_uri, item.credits]))
    const labels = new Map(requirements.map(({ uri, label }) => [uri, label]))
    const resolvedTerms = evidence.filter((item) => item.origin === 'U' && item.status === 'accepted' && item.source?.quote)
    const directSkills = new Set(evidence.filter((item) => item.origin === 'B' && item.status === 'accepted').map((item) => item.uri))
    const resolvedBySkill = new Map()
    for (const item of resolvedTerms) {
        if (!directSkills.has(item.uri) && !resolvedBySkill.has(item.uri)) resolvedBySkill.set(item.uri, item)
    }
    const readyConfigs = configs.map(([key]) => key).filter((key) => result.configurations?.[key]?.status === 'ready')
    const directOnly = partial && readyConfigs.length === 1 && readyConfigs[0] === 'B'
    const incompleteStage = partial
        ? Object.values(result.stages ?? {}).find((stage) => !['ready', 'not_needed'].includes(stage.status) && stage.reason)
        : null
    const credited = evidence.filter(
        (item) =>
            item.status === 'accepted' &&
            item.credit > 0 &&
            readyConfigs.some(
                (key) =>
                    configOrigins[key].includes(item.origin) && Math.abs(creditsByRequirement.get(item.uri)?.[key] - item.credit) <= 1e-9
            )
    )
    const creditedItems = new Set(credited)
    const otherEvidence = evidence.filter((item) => !creditedItems.has(item))
    const directMatches = directOnly ? requirements.filter(({ uri }) => creditsByRequirement.get(uri)?.B > 0) : []
    const gains = requirements
        .map((requirement) => ({ requirement, credits: creditsByRequirement.get(requirement.uri) }))
        .filter(({ credits }) => Number.isFinite(credits?.B) && Number.isFinite(credits?.BTU) && credits.BTU > credits.B)
        .map(({ requirement, credits }) => ({
            requirement,
            gain: credits.BTU - credits.B,
            combinedOnly: [credits.BU, credits.BT].every((credit) => Number.isFinite(credit) && credit < credits.BTU),
            quotes: credited.filter(
                (item) => item.uri === requirement.uri && Math.abs(item.credit - credits.BTU) <= 1e-9 && item.source?.quote
            ),
        }))
        .sort((a, b) => Number(b.combinedOnly) - Number(a.combinedOnly) || b.gain - a.gain)
    return (
        <div className={styles.result}>
            <h4>
                {directOnly
                    ? 'Saved screening result · Direct matching only'
                    : partial
                      ? 'Saved screening result · Partial'
                      : 'Saved screening result'}
            </h4>
            <p>
                {result.execution_mode === 'live'
                    ? 'Recorded from a live run.'
                    : result.execution_mode === 'frozen'
                      ? 'Frozen replay of a historical run.'
                      : 'Execution mode unavailable.'}
            </p>
            <p className={styles.hint}>
                Weighted requirement coverage uses a study cutoff of <strong>{result.threshold ?? 0.25}</strong>.
            </p>
            <div className={styles.tableWrap}>
                <table className={styles.table}>
                    <caption>Coverage by configuration</caption>
                    <thead>
                        <tr>
                            <th scope="col">Configuration</th>
                            <th scope="col">Coverage</th>
                            <th scope="col">Screening status</th>
                        </tr>
                    </thead>
                    <tbody>
                        {configs.map(([key, label]) => {
                            const entry = result.configurations?.[key]
                            const valid = entry?.status === 'ready' && typeof entry.score === 'number' && Number.isFinite(entry.score)
                            return (
                                <tr key={key}>
                                    <th scope="row">{label}</th>
                                    <td>{valid ? number(entry.score) : '—'}</td>
                                    <td>
                                        {valid
                                            ? entry.advances === true
                                                ? 'Meets cutoff'
                                                : entry.advances === false
                                                  ? 'Below cutoff'
                                                  : 'Decision unavailable'
                                            : entry?.status === 'ready'
                                              ? 'unavailable'
                                              : display(entry?.status)}
                                    </td>
                                </tr>
                            )
                        })}
                    </tbody>
                </table>
            </div>
            <p className={styles.hint}>B = direct matching · U = term resolution · T = transfer inference</p>
            {partial && (
                <p className={styles.hint}>
                    {incompleteStage && `${stageReason(incompleteStage.reason)} `}A dash means that configuration produced no score.
                </p>
            )}
            {directOnly && requirements.length > 0 && (
                <>
                    <h4>What counted in this run</h4>
                    <p>
                        {directMatches.length} of {requirements.length} requirements received direct credit.
                    </p>
                    {directMatches.map((requirement) => (
                        <RequirementEvidence
                            key={requirement.uri}
                            requirement={requirement}
                            quotes={credited.filter((item) => item.uri === requirement.uri && item.source?.quote)}
                        >
                            {creditNumber.format(creditsByRequirement.get(requirement.uri).B)} direct credit
                        </RequirementEvidence>
                    ))}
                </>
            )}
            {gains.length > 0 && (
                <>
                    <h4>What changed from B to B+T+U</h4>
                    <p className={styles.hint}>
                        Expand a requirement to compare the job and résumé excerpts. Review each skill mapping for fit.
                    </p>
                    {gains.map(({ requirement, gain, combinedOnly, quotes }) => (
                        <RequirementEvidence
                            key={requirement.uri}
                            requirement={requirement}
                            quotes={quotes}
                            skillEvidence={resolvedBySkill}
                        >
                            +{creditNumber.format(gain)} credit
                            {combinedOnly && ' · Highest credit with both stages'}
                        </RequirementEvidence>
                    ))}
                </>
            )}
            {resolvedTerms.length > 0 && (
                <details className={styles.disclosure}>
                    <summary>Term explanations ({resolvedTerms.length})</summary>
                    <p className={styles.hint}>
                        These terms were linked to skills in ESCO, the skills taxonomy. A linked term earns coverage only if it supports a
                        job requirement.
                    </p>
                    {resolvedTerms.map((item) => (
                        <div className={styles.evidence} key={item.evidence_id}>
                            <strong>{item.source.quote}</strong>
                            {labels.has(item.uri) && ` · ${labels.get(item.uri)}`}
                            {item.relation === 'alias' && ' · Recognized alias'}
                            {item.relation === 'version' && ' · Recognized version of a skill'}
                            <KnowledgeReference citation={item.knowledge_citation} />
                        </div>
                    ))}
                </details>
            )}
            <details className={styles.disclosure}>
                <summary>Full screening audit</summary>
                <h4>Stage status</h4>
                <ul className={styles.stages}>
                    {['B', 'U', 'T_base', 'T_both'].map((key) => (
                        <li key={key}>
                            <strong>{key.replaceAll('_', ' ')}:</strong> {display(result.stages?.[key]?.status)}
                            {result.stages?.[key]?.reason ? ` — ${stageReason(result.stages[key].reason)}` : ''}
                        </li>
                    ))}
                </ul>
                <h4>Requirement contributions</h4>
                <p className={styles.hint}>Each configuration uses the maximum eligible evidence credit for each requirement.</p>
                {requirements.length === 0 && <p>No requirements were available for scoring.</p>}
                {requirements.map((requirement, index) => {
                    const credits = creditsByRequirement.get(requirement.uri)
                    return (
                        <div className={styles.requirement} key={`${requirement.uri}-${index}`}>
                            <strong>{requirement.label || requirement.uri || 'Requirement'}</strong>
                            <span className={styles.hint}> · Weight {number(requirement.weight)}</span>
                            <p className={styles.credits}>
                                {configs.map(([key, label], i) => (
                                    <span key={key}>
                                        {i > 0 && ' · '}
                                        {label}: {number(credits?.[key])}
                                    </span>
                                ))}
                            </p>
                            {(requirement.source_mentions || []).map((quote, i) => (
                                <SourceQuote key={i} source={quote} />
                            ))}
                        </div>
                    )
                })}
                <h4>Evidence behind awarded credits</h4>
                <p className={styles.hint}>
                    Source verification confirms that a quote appears in the text. Semantic support requires review.
                </p>
                {credited.length === 0 && <p>No evidence earned credit in the scored configurations.</p>}
                <AuditEvidence items={credited} labels={labels} />
                {otherEvidence.length > 0 && (
                    <details className={styles.disclosure}>
                        <summary>Other evidence considered ({otherEvidence.length})</summary>
                        <p className={styles.hint}>
                            Includes skills outside the job requirements, lower-credit evidence, and resolution records from unavailable
                            stages.
                        </p>
                        <AuditEvidence items={otherEvidence} labels={labels} />
                    </details>
                )}
                {result.limitations?.length > 0 && (
                    <>
                        <h4>Limitations</h4>
                        <ul className={styles.stages}>
                            {result.limitations.map((limitation, i) => (
                                <li key={i}>{limitation}</li>
                            ))}
                        </ul>
                    </>
                )}
            </details>
        </div>
    )
}

// A new component instance belongs to exactly one candidate/job pair, even if a parent
// swaps cards without closing the dialog. Unmount cleanup invalidates all late responses.
export default function ScreeningPanel({ jobId, candidateId }) {
    return <ScreeningForPair key={`${candidateId}:${jobId}`} jobId={jobId} candidateId={candidateId} />
}

function ScreeningForPair({ jobId, candidateId }) {
    const [capability, setCapability] = useState(null)
    const [capabilityError, setCapabilityError] = useState(null)
    const [capabilityAttempt, setCapabilityAttempt] = useState(0)
    const [rechecking, setRechecking] = useState(false)
    const [runId, setRunId] = useState(null)
    const [run, setRun] = useState(null)
    const [restoring, setRestoring] = useState(true)
    const [error, setError] = useState(null)
    const [submitting, setSubmitting] = useState(false)
    const [pollAttempt, setPollAttempt] = useState(0)
    const generation = useRef(0)
    const submittingRef = useRef(false)

    useEffect(() => {
        let active = true
        const current = generation.current
        const restore = async () => {
            try {
                const latest = await api('/me/screening-runs', { params: { job_id: jobId } })
                if (!active || generation.current !== current || !belongsToPair(latest, jobId, candidateId)) return
                setRun(visibleRun(latest))
                setRunId(latest.run_id)
            } catch {
                // The run button remains available if the history read fails.
            } finally {
                if (active && generation.current === current) setRestoring(false)
            }
        }
        restore()
        return () => {
            active = false
        }
    }, [jobId, candidateId])

    useEffect(() => {
        let active = true
        let timer
        const load = async () => {
            try {
                const value = await api('/me/screening-capabilities')
                if (!active) return
                setCapability(value)
                setCapabilityError(null)
            } catch (err) {
                if (!active) return
                setCapability(null)
                setCapabilityError(err.message || 'Screening capabilities unavailable.')
            } finally {
                if (active) setRechecking(false)
            }
            if (active) timer = setTimeout(load, CAPABILITY_MS)
        }
        load()
        return () => {
            active = false
            clearTimeout(timer)
        }
    }, [capabilityAttempt])

    useEffect(() => {
        if (!runId) return undefined
        let active = true
        const pollGeneration = generation.current
        let timer
        const poll = async () => {
            try {
                const value = await api(`/me/screening-runs/${encodeURIComponent(runId)}`)
                if (!active || generation.current !== pollGeneration) return
                if (value?.run_id !== runId || !belongsToPair(value, jobId, candidateId)) {
                    setRun(null)
                    setError('The screening response does not match this candidate and job.')
                    return
                }
                // Non-terminal and stale responses never expose retained result content.
                setRun(visibleRun(value))
                setError(null)
                if (['requested', 'running', 'done', 'partial'].includes(value.status)) timer = setTimeout(poll, POLL_MS)
            } catch (err) {
                if (!active || generation.current !== pollGeneration) return
                if (err.status === 404) setRunId(null)
                setRun(null)
                setError(err.message || 'Could not load the screening run.')
            }
        }
        timer = setTimeout(poll, 0)
        return () => {
            active = false
            clearTimeout(timer)
        }
    }, [runId, jobId, candidateId, pollAttempt])
    useEffect(
        () => () => {
            generation.current += 1
        },
        []
    )

    const request = async () => {
        if (submittingRef.current) return
        submittingRef.current = true
        const current = ++generation.current
        setSubmitting(true)
        setError(null)
        setRun(null)
        setRunId(null)
        try {
            const response = await api('/me/screening-runs', { method: 'POST', body: { job_id: jobId } })
            if (generation.current !== current) return
            if (!response.run_id || response.job_id !== jobId || response.candidate_id !== candidateId) {
                setError('The screening request did not match this candidate and job.')
                return
            }
            setRun({ ...response, result: null })
            setRunId(response.run_id)
            setPollAttempt((n) => n + 1)
        } catch (err) {
            if (generation.current !== current) return
            if (err.code === 'screening_run_in_progress' && err.details?.run_id) {
                setRun({ status: 'requested', execution_mode: 'live', result: null })
                setRunId(err.details.run_id)
                setPollAttempt((n) => n + 1)
            } else setError(err.message || 'Could not start screening.')
        } finally {
            if (generation.current === current) {
                submittingRef.current = false
                setSubmitting(false)
            }
        }
    }
    const inProgress = submitting || activeStatuses.includes(run?.status)
    const workerUnavailable = capability?.worker_status === 'unavailable'
    const retryStatus = Boolean(error && runId)
    const result = run?.result
    const progress = run?.progress
    let availability = 'Checking worker availability…'
    if (workerUnavailable) availability = capabilityAttempt ? 'The screening worker is still offline.' : 'The screening worker is offline.'
    else if (capabilityError) availability = capabilityError
    else if (capability?.worker_status === 'partial') availability = 'Some screening stages are unavailable.'
    else if (capability) availability = 'Worker ready.'
    let actionLabel = runId ? 'Run screening again' : 'Run screening'
    if (submitting) actionLabel = 'Requesting…'
    else if (restoring) actionLabel = 'Checking previous run…'
    else if (run?.status === 'requested') actionLabel = 'Screening queued…'
    else if (run?.status === 'running') actionLabel = 'Screening in progress…'
    else if (retryStatus) actionLabel = 'Retry status'
    else if (error || run?.status === 'failed' || run?.status === 'stale') actionLabel = 'Retry screening'
    return (
        <section className={styles.panel} aria-label="Selected-job screening">
            <h3>Screen this job</h3>
            <p className={styles.hint}>Screening measures requirement coverage separately from your matching score.</p>
            {result && <ScreeningResult result={result} partial={run.status === 'partial'} />}
            <div className={styles.capability}>
                <strong>New screening runs</strong>
                <p className={styles.availability} role="status">
                    {rechecking ? 'Checking worker availability…' : availability}
                </p>
                {(workerUnavailable || capabilityError) && (
                    <button
                        type="button"
                        className={styles.link}
                        disabled={rechecking}
                        onClick={() => {
                            setRechecking(true)
                            setCapabilityAttempt((n) => n + 1)
                        }}
                    >
                        {rechecking ? 'Checking…' : 'Check again'}
                    </button>
                )}
                {capability?.worker_status === 'partial' && (
                    <ul className={styles.stages}>
                        {['B', 'U', 'T']
                            .filter((key) => capability.stages?.[key]?.status === 'unavailable')
                            .map((key) => (
                                <li key={key}>
                                    {key}: {display(capability.stages[key].reason)}
                                </li>
                            ))}
                    </ul>
                )}
            </div>
            {(!workerUnavailable || retryStatus || inProgress || restoring) && (
                <button
                    type="button"
                    className="btn outlined"
                    onClick={() => {
                        if (retryStatus) {
                            setError(null)
                            setPollAttempt((n) => n + 1)
                        } else request()
                    }}
                    disabled={restoring || inProgress}
                >
                    {actionLabel}
                </button>
            )}
            {error && <p role="alert">{error}</p>}
            {run && !result && (
                <div aria-live="polite">
                    <p>
                        <strong>Run status:</strong> {run.status === 'partial' ? 'Partial' : display(run.status)}
                        {run.execution_mode ? ` · ${display(run.execution_mode)}` : ''}
                    </p>
                    {activeStatuses.includes(run.status) && (
                        <p role="status">
                            {run.status === 'requested' ? 'Waiting for the screening worker' : 'Screening is running'}
                            {typeof progress?.stage === 'string' ? ` · ${stageNames[progress.stage] || display(progress.stage)}` : ''}
                            {typeof progress?.detail === 'string' ? ` · ${progress.detail}` : ''}
                            {Number.isFinite(progress?.completed) && Number.isFinite(progress?.total)
                                ? ` · ${progress.completed} of ${progress.total}`
                                : ''}
                            . You can close this panel and return to this run.
                        </p>
                    )}
                    {run.status === 'failed' && <p role="alert">{run.error?.message || 'Screening failed. Try again.'}</p>}
                    {run.status === 'stale' && (
                        <p role="alert">A source changed after this run. Its previous coverage and evidence are hidden.</p>
                    )}
                    {resultStatuses.includes(run.status) && <p role="status">The screening result is unavailable.</p>}
                </div>
            )}
        </section>
    )
}
