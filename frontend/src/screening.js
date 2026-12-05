import { useEffect, useState } from 'react'
import { api } from './api'

// Whether the API has screening switched on. A 404 (or any error) means off, and the portal then shows no
// screening page, notice or control. Asked once per page load.
let cached = null

export function fetchScreeningStatus() {
    if (!cached) cached = api('/screening/status').catch(() => ({ enabled: false }))
    return cached
}

export function resetScreeningStatus() {
    cached = null
}

export function useScreeningStatus(enabledFor) {
    const [status, setStatus] = useState({ enabled: false, loaded: false })
    useEffect(() => {
        let active = true
        if (!enabledFor) {
            setStatus({ enabled: false, loaded: true })
            return undefined
        }
        fetchScreeningStatus().then((s) => active && setStatus({ ...s, enabled: Boolean(s.enabled), loaded: true }))
        return () => {
            active = false
        }
    }, [enabledFor])
    return status
}
