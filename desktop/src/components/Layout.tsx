import React from 'react'
import { useTranslation } from 'react-i18next'
import {
  LayoutDashboard,
  GitBranch,
  Server,
  Terminal,
  Settings,
  Power,
  ChevronLeft,
} from 'lucide-react'
import { LanguageSwitcher } from './LanguageSwitcher'

async function closeApplicationWindow() {
  if (typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window) {
    try {
      const { getCurrentWindow } = await import('@tauri-apps/api/window')
      await getCurrentWindow().close()
      return
    } catch {
      // Fallback below
    }
  }
  window.close()
}

type NavItem = {
  id: string
  label: string
  Icon: React.ComponentType<{ className?: string }>
}

const NAV: NavItem[] = [
  { id: 'dashboard', label: 'nav.dashboard', Icon: LayoutDashboard },
  { id: 'router', label: 'nav.router', Icon: GitBranch },
  { id: 'backends', label: 'nav.backends', Icon: Server },
  { id: 'chat', label: 'nav.chat', Icon: Terminal },
  { id: 'settings', label: 'nav.settings', Icon: Settings },
]

interface LayoutProps {
  children: React.ReactNode
  section?: string
  onSectionChange?: (id: string) => void
}

export function Layout({ children, section: sectionProp, onSectionChange }: LayoutProps) {
  const { t, i18n } = useTranslation()
  const [collapsed, setCollapsed] = React.useState(false)
  const [currentSection, setCurrentSection] = React.useState('dashboard')
  const activeSection = sectionProp ?? currentSection

  return (
    <div className="app-shell flex flex-col h-screen overflow-hidden">
      {/* Header */}
      <header className="h-16 border-b border-industrial-border flex items-center justify-between px-5 bg-industrial-surface z-40 shrink-0">
        <div className="flex items-center gap-3">
          <button
            onClick={() => setCollapsed(!collapsed)}
            className="p-2 hover:bg-industrial-elevated rounded-none transition-colors"
            aria-label="Toggle sidebar"
          >
            <ChevronLeft className={`w-5 h-5 text-industrial-ink-muted ${collapsed ? 'rotate-180' : ''}`} />
          </button>
          <div className="flex items-center gap-3 hidden sm:flex">
            <div className="w-8 h-8 flex items-center justify-center shrink-0">
              <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" fill="none" className="w-8 h-8" aria-hidden="true">
                <rect x="1" y="1" width="30" height="30" fill="#0f172a" stroke="#334155" strokeWidth="1.5" />
                <line x1="16" y1="3" x2="16" y2="29" stroke="#1e293b" strokeWidth="1" />
                <line x1="3" y1="16" x2="29" y2="16" stroke="#1e293b" strokeWidth="1" />
                <line x1="5" y1="16" x2="12" y2="16" stroke="#f8fafc" strokeWidth="2" strokeLinecap="square" />
                <rect x="4" y="14.5" width="3" height="3" fill="#f8fafc" />
                <polyline points="16,16 20,9.5 24,9.5" stroke="#22c55e" strokeWidth="2" strokeLinecap="square" strokeLinejoin="miter" />
                <polyline points="16,16 20,22.5 24,22.5" stroke="#f97316" strokeWidth="2" strokeLinecap="square" strokeLinejoin="miter" />
                <rect x="23.5" y="7" width="4.5" height="4.5" fill="#22c55e" />
                <rect x="23.5" y="20.5" width="4.5" height="4.5" fill="#f97316" />
                <polygon points="16,10.5 21.5,16 16,21.5 10.5,16" fill="#ffffff" stroke="#0f172a" strokeWidth="1" />
                <rect x="14.5" y="14.5" width="3" height="3" fill="#0f172a" />
              </svg>
            </div>
            <div className="flex flex-col">
              <h1 className="text-sm font-bold text-industrial-ink tracking-tight leading-none">
                {t('app.title')}
              </h1>
              <p className="text-[10px] text-industrial-ink-muted leading-none font-mono tabular-nums">
                {t('app.tagline')}
              </p>
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <LanguageSwitcher current={i18n.language as 'en' | 'ru' | 'ja'} onChange={i18n.changeLanguage} />
          <button
            onClick={() => {
              void closeApplicationWindow()
            }}
            className="p-2 text-industrial-ink-muted hover:text-industrial-accent hover:bg-industrial-elevated rounded-none transition-colors"
            aria-label="Exit"
          >
            <Power className="w-4 h-4" />
          </button>
        </div>
      </header>

      <div className="flex-1 flex overflow-hidden">
        {/* Sidebar */}
        <aside
          className={`w-72 shrink-0 border-r border-industrial-border bg-industrial-surface flex flex-col transition-all duration-300 ${
            collapsed ? 'w-16' : ''
          }`}
        >
          <nav className="flex-1 overflow-y-auto p-3 space-y-0.5 orch-scrollbar">
            {NAV.map((item) => {
              const active = activeSection === item.id
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    onSectionChange?.(item.id)
                    setCurrentSection(item.id)
                  }}
                  className={`flex items-center gap-3 w-full px-3 py-2.5 rounded-none text-xs transition-colors ${
                    active
                      ? 'bg-industrial-elevated text-industrial-accent border-r-2 border-r-industrial-accent pr-2 shadow-[inset_0_0_8px_rgba(255,107,0,0.08)]'
                      : 'text-industrial-ink-muted hover:bg-industrial-bg/40 hover:text-industrial-accent border-transparent'
                  }`}
                >
                  {React.createElement(item.Icon, {
                    className: `w-5 h-5 flex-shrink-0 ${
                      active ? 'text-industrial-accent' : 'text-industrial-ink-muted'
                    }`
                  })}
                  {!collapsed && (
                    <span className={active ? 'font-medium text-industrial-ink' : 'text-industrial-ink-muted'}>
                      {t(item.label)}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>
          <div className="p-3 border-t border-industrial-border">
            <button
              onClick={() => {
                void closeApplicationWindow()
              }}
              className="w-full py-2.5 px-3 rounded-none text-sm flex items-center gap-3 text-industrial-ink-muted hover:bg-industrial-elevated hover:text-industrial-accent transition-colors"
            >
              <Power className="w-4 h-4 shrink-0" />
              <span className={collapsed ? 'hidden' : 'block'}>{t('nav.exit')}</span>
            </button>
          </div>
        </aside>

        {/* Main content */}
        <main className="flex-1 overflow-y-auto bg-industrial-bg p-6 orch-scrollbar">
          <div className="max-w-7xl mx-auto w-full">{children}</div>
        </main>
      </div>
    </div>
  )
}
