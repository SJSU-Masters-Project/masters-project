import React from 'react'
import { createRoot } from 'react-dom/client'
import '/@qa-src/theme.css'
import '/@qa-src/shell.css'
import CareerMatchPage from '/@qa-src/pages/CareerMatchPage.jsx'
import { SessionProvider } from '/@qa-src/session.jsx'

createRoot(document.getElementById('root')).render(
    <SessionProvider>
        <CareerMatchPage />
    </SessionProvider>
)
