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

function Routes({ path }) {
    const job = matchPath('/jobs/:id', path)
    if (path === '/' || path === '/jobs') return <JobsPage />
    if (job) return <JobDetailPage key={job.id} id={job.id} />
    if (path === '/career-match') return <CareerMatchPage />
    if (path === '/profile') return <ProfilePage />
    if (path === '/resumes') return <ResumesPage />
    if (path === '/employer') return <EmployerPage />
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

export default function Portal() {
    const { path } = useLocation()
    const [theme, toggleTheme] = useTheme()
    return (
        <Shell path={path} theme={theme} toggleTheme={toggleTheme}>
            <Routes path={path} />
        </Shell>
    )
}
