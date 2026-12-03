import React from 'react'
import { createRoot } from 'react-dom/client'
import { ClerkProvider } from '@clerk/react'
import { LoginPage, SignUpPage } from './LoginPage'
import Shell, { useTheme } from './Shell'
import { SessionProvider, useSession } from './session'
import { DemoLoginPage, DemoSessionProvider } from './demoSession'
import { Link, matchPath, navigate, useLocation } from './router'
import { EmptyState, Page } from './ui'
import EmployerPage from './pages/EmployerPage'
import JobDetailPage from './pages/JobDetailPage'
import JobsPage from './pages/JobsPage'
import CareerMatchPage from './pages/CareerMatchPage'
import ProfilePage from './pages/ProfilePage'
import ResumesPage from './pages/ResumesPage'
import SkillsPage from './pages/SkillsPage'
import ApplicationsPage from './pages/ApplicationsPage'
import JobScreeningPage from './pages/JobScreeningPage'
import AdminPage from './pages/AdminPage'
import './theme.css'

function NotFound() {
    return (
        <Page>
            <EmptyState
                action={
                    <Link to="/jobs" className="btn contained">
                        Browse jobs
                    </Link>
                }
            >
                We could not find that page.
            </EmptyState>
        </Page>
    )
}

function Routes({ path }) {
    const job = matchPath('/jobs/:id', path)
    const screen = matchPath('/employer/jobs/:id', path)
    if (path === '/' || path === '/jobs') return <JobsPage />
    if (job) return <JobDetailPage key={job.id} id={job.id} />
    if (path === '/career-match') return <CareerMatchPage />
    if (path === '/profile') return <ProfilePage />
    if (path === '/resumes') return <ResumesPage />
    if (path === '/skills') return <SkillsPage notFound={<NotFound />} />
    if (path === '/employer') return <EmployerPage />
    if (screen) return <JobScreeningPage key={screen.id} id={screen.id} notFound={<NotFound />} />
    if (path === '/applications') return <ApplicationsPage notFound={<NotFound />} />
    if (path === '/admin') return <AdminPage notFound={<NotFound />} />
    return <NotFound />
}

function Root() {
    const { path } = useLocation()
    const { isLoggedIn, signIn } = useSession()
    const [theme, toggleTheme] = useTheme()

    if (path === '/login' || path === '/sign-up') {
        if (isLoggedIn) {
            queueMicrotask(() => navigate('/', { replace: true }))
            return null
        }
        if (DEMO_AUTH) return <DemoLoginPage onSignIn={signIn} />
        return path === '/login' ? <LoginPage /> : <SignUpPage />
    }
    return (
        <Shell path={path} theme={theme} toggleTheme={toggleTheme}>
            <Routes path={path} />
        </Shell>
    )
}

// Local demo runs sign in through the API's development login instead of Clerk (never in production builds).
const DEMO_AUTH = import.meta.env.VITE_DEMO_AUTH === 'true'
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
