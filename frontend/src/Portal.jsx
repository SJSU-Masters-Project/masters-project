import React from 'react'
import Shell, { useTheme } from './Shell'
import { Link, matchPath, useLocation } from './router'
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

export default function Portal() {
    const { path } = useLocation()
    const [theme, toggleTheme] = useTheme()
    return (
        <Shell path={path} theme={theme} toggleTheme={toggleTheme}>
            <Routes path={path} />
        </Shell>
    )
}
