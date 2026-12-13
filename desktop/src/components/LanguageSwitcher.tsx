/*
 * ORCHESTRA — LanguageSwitcher
 *
 * Locale selector bound to i18next. English / Russian / Japanese.
 */

import { useTranslation } from 'react-i18next'
import { Globe } from 'lucide-react'
import type { Locale } from '../i18n'

interface LanguageSwitcherProps {
  current: Locale
  onChange: (lng: Locale) => void
}

const LABELS: Record<Locale, string> = {
  en: 'English',
  ru: 'Русский',
  ja: '日本語',
}

export function LanguageSwitcher({ current, onChange }: LanguageSwitcherProps) {
  const { t, i18n } = useTranslation()

  return (
    <div className="flex items-center gap-2">
      <Globe className="w-4 h-4 text-industrial-ink-muted shrink-0" />
      <select
        value={current}
        onChange={(e) => {
          const lng = e.target.value as Locale
          i18n.changeLanguage(lng)
          onChange(lng)
        }}
        className="orch-input px-2 py-1.5 rounded-none text-[11px] font-mono text-industrial-ink bg-industrial-bg border border-industrial-border w-24 focus:border-industrial-accent outline-none"
      >
        {(['en', 'ru', 'ja'] as Locale[]).map((code) => (
          <option key={code} value={code}>
            {LABELS[code]}
          </option>
        ))}
      </select>
      <span className="text-[10px] text-industrial-ink-muted font-mono hidden sm:block">
        {t('settings.language')}
      </span>
    </div>
  )
}
