import React from 'react'
import { createRoot } from 'react-dom/client'
import { ClerkProvider } from '@clerk/react'
import { LoginPage, SignUpPage } from './LoginPage'
import Portal from './Portal'
import { SessionProvider, useSession } from './session'
import { navigate, useLocation } from './router'
import './theme.css'

function Root() {
    const { path } = useLocation()
    const { isLoggedIn } = useSession()

    if (path === '/login' || path === '/sign-up') {
        if (isLoggedIn) {
            queueMicrotask(() => navigate('/', { replace: true }))
            return null
        }
        return path === '/login' ? <LoginPage /> : <SignUpPage />
    }
    return <Portal />
}

const clerkKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY
if (!clerkKey) throw new Error('Set VITE_CLERK_PUBLISHABLE_KEY in frontend/.env.local (see README).')

createRoot(document.getElementById('root')).render(
    <ClerkProvider publishableKey={clerkKey} signInUrl="/login" signUpUrl="/sign-up" afterSignOutUrl="/">
        <SessionProvider>
            <Root />
        </SessionProvider>
    </ClerkProvider>
)
