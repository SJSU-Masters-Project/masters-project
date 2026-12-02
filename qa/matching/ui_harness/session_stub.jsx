// QA-ONLY replacement for src/session.jsx (Clerk sign-in shell). Everything else is the real app.
import React, { createContext, useContext, useEffect, useState } from 'react'
import { api, setTokenProvider } from '/@qa-src/api'

const Ctx = createContext(null)
export const QA_USERS = JSON.parse(import.meta.env.VITE_QA_USERS || '{}') // {label: email}

export function SessionProvider({ children }) {
    const [label, setLabel] = useState(sessionStorage.getItem('qa_as') || Object.keys(QA_USERS)[0])
    const [user, setUser] = useState(null)
    setTokenProvider(async () => `dev:${QA_USERS[label]}:candidate`)
    useEffect(() => {
        setUser(null)
        api('/me').then(setUser, () => setUser(null))
    }, [label])
    const switchTo = (l) => { sessionStorage.setItem('qa_as', l); setLabel(l) }
    if (!user) return <p>QA harness: loading {label}…</p>
    const value = { user, isLoggedIn: true, isCandidate: true, isEmployer: false, signOut: () => {} }
    return (
        <Ctx.Provider value={value}>
            <div id="qa-bar" style={{ padding: 8, background: '#fee', fontSize: 12 }}>
                QA harness (Clerk bypassed) — acting as{' '}
                {Object.keys(QA_USERS).map((l) => (
                    <button key={l} data-qa-user={l} disabled={l === label} onClick={() => switchTo(l)}>{l}</button>
                ))}
            </div>
            {children}
        </Ctx.Provider>
    )
}
export const useSession = () => useContext(Ctx)
