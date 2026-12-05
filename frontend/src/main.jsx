import React from 'react'
import { createRoot } from 'react-dom/client'
import { ClerkProvider } from '@clerk/react'
import { LoginPage, SignUpPage } from './LoginPage'
import Portal from './Portal'
import { SessionProvider, useSession } from './session'
import { DemoLoginPage, DemoSessionProvider } from './demoSession'
import { navigate, useLocation } from './router'
import './theme.css'

// Local demo runs sign in through the API's development login instead of Clerk (never in production builds).
const DEMO_AUTH = import.meta.env.VITE_DEMO_AUTH === 'true'

function Root() {
    const { path } = useLocation()
    const { isLoggedIn, signIn } = useSession()

    if (path === '/login' || path === '/sign-up') {
        if (isLoggedIn) {
            queueMicrotask(() => navigate('/', { replace: true }))
            return null
        }
        if (DEMO_AUTH) return <DemoLoginPage onSignIn={signIn} />
        return path === '/login' ? <LoginPage /> : <SignUpPage />
    }
    return <Portal />
}

const clerkKey = import.meta.env.VITE_CLERK_PUBLISHABLE_KEY
if (!clerkKey && !DEMO_AUTH) throw new Error('Set VITE_CLERK_PUBLISHABLE_KEY in frontend/.env.local (see README).')

createRoot(document.getElementById('root')).render(
    DEMO_AUTH ? (
        <DemoSessionProvider>
            <Root />
        </DemoSessionProvider>
    ) : (
        <ClerkProvider publishableKey={clerkKey} signInUrl="/login" signUpUrl="/sign-up" afterSignOutUrl="/">
            <SessionProvider>
                <Root />
            </SessionProvider>
        </ClerkProvider>
    )
)
