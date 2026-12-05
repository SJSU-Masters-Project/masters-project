import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { LogIn } from 'lucide-react'
import { api, setTokenProvider } from './api'
import { navigate } from './router'
import { SessionContext } from './session'
import './login.css'

// Local demo sign-in, used only when VITE_DEMO_AUTH is "true" (with the API's CAREERS_DEV_AUTH on). It signs in
// as one of a few demo users through the API's development login; production always uses Clerk.
export const DEMO_USERS = [
    { email: 'demo.candidate@example.com', role: 'candidate', label: 'Candidate' },
    { email: 'demo.employer@example.com', role: 'employer', label: 'Employer' },
    { email: 'demo.admin@example.com', role: 'admin', label: 'Admin' },
]
const KEY = 'careers.demoUser'

function stored() {
    try {
        return JSON.parse(localStorage.getItem(KEY)) || null
    } catch {
        return null
    }
}

export function DemoSessionProvider({ children }) {
    const [login, setLogin] = useState(stored)
    const [user, setUser] = useState(null)
    setTokenProvider(async () => (login ? `dev:${login.email}:${login.role}` : null))

    useEffect(() => {
        let active = true
        setUser(null)
        if (login)
            api('/me').then(
                (u) => active && setUser(u),
                () => active && setLogin(null)
            )
        return () => {
            active = false
        }
    }, [login])

    const signIn = useCallback((l) => {
        try {
            localStorage.setItem(KEY, JSON.stringify(l))
        } catch {
            /* the session still works for this page load */
        }
        setLogin(l)
        navigate('/', { replace: true })
    }, [])
    const signOut = useCallback(() => {
        try {
            localStorage.removeItem(KEY)
        } catch {
            /* nothing stored */
        }
        setLogin(null)
        navigate('/', { replace: true })
    }, [])
    const value = useMemo(
        () => ({
            user,
            isLoggedIn: Boolean(user),
            isCandidate: user?.role === 'candidate',
            isEmployer: user?.role === 'employer',
            isAdmin: user?.role === 'admin',
            signOut,
            signIn,
        }),
        [user, signOut, signIn]
    )
    if (login && !user) return <p>Loading your account…</p>
    return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>
}

export function DemoLoginPage({ onSignIn }) {
    return (
        <div className="login-page">
            <div className="login-card">
                <div className="login-wordmark">
                    my<em>Academic</em> Careers
                </div>
                <h1 className="login-title">
                    <LogIn size={26} aria-hidden="true" className="login-title-icon" /> Sign in
                </h1>
                <p className="login-subtitle">Choose a demo account for the local prototype.</p>
                {DEMO_USERS.map((u) => (
                    <button key={u.email} type="button" className="login-btn outlined block" onClick={() => onSignIn(u)}>
                        {u.label} · {u.email}
                    </button>
                ))}
                <p className="login-note">Demo accounts with sample data.</p>
            </div>
        </div>
    )
}
