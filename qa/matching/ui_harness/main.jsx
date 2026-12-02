import React from 'react'
import { createRoot } from 'react-dom/client'
import '/@qa-src/theme.css'
import '/@qa-src/shell.css'
import Shell, { useTheme } from '/@qa-src/Shell.jsx'
import CareerMatchPage from '/@qa-src/pages/CareerMatchPage.jsx'
import { SessionProvider } from '/@qa-src/session.jsx'

function App() {
    const [theme, toggleTheme] = useTheme()
    return (
        <Shell path="/career-match" theme={theme} toggleTheme={toggleTheme}>
            <CareerMatchPage />
        </Shell>
    )
}

createRoot(document.getElementById('root')).render(
    <SessionProvider>
        <App />
    </SessionProvider>
)
