/*
 * ORCHESTRA — App root
 *
 * Wraps the industrial shell (Layout) with the control-plane views.
 * Global CSS are imported here; i18n is initialized in main.tsx.
 */

import React from 'react'
import { Layout } from './components/Layout'
import { Dashboard } from './components/Dashboard'
import { RouterView } from './components/RouterView'
import './index.css'

export type Section = 'dashboard' | 'router' | 'backends' | 'chat' | 'settings'

const VALID_SECTIONS = new Set<Section>(['dashboard', 'router', 'backends', 'chat', 'settings'])

export function App() {
  const [section, setSection] = React.useState<Section>('dashboard')

  return (
    <Layout
      section={section}
      onSectionChange={(id) => {
        if (VALID_SECTIONS.has(id as Section)) {
          setSection(id as Section)
        }
      }}
    >
      {section === 'dashboard' ? <Dashboard /> : <RouterView section={section} />}
    </Layout>
  )
}

export default App
