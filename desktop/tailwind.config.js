/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        industrial: {
          bg: '#ffffff',
          surface: '#f8fafc',
          elevated: '#f1f5f9',
          border: '#cbd5e1',
          'border-hover': '#94a3b8',
          accent: '#0f172a',
          'accent-hover': '#334155',
          ink: '#0f172a',
          'ink-muted': '#64748b',
          'ink-dim': '#94a3b8',
          ok: '#22c55e',
          warn: '#f59e0b',
          err: '#ef4444',
        },
      },
      fontFamily: {
        mono: [
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'Monaco',
          'Consolas',
          '"Liberation Mono"',
          'monospace',
        ],
      },
    },
  },
  plugins: [],
}
