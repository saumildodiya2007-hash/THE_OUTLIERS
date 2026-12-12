---
name: "Student Support Radar"
description: "A calm, approachable, and crystal-clear design system for non-technical school advisors tracking student academic risk."
---

## Overview

Student Support Radar is designed for school advisors, counselors, and student success coordinators who need to spot students at academic risk, understand why in plain human language, and take timely supportive action. The aesthetic is **Minimalist & Calm Modern**: generous whitespace, soft rounded cards, gentle tonal elevation, and a single crisp cyan accent (`#06B6D4`) paired with clear, accessible risk indicators (High red, Medium amber, Low green). Every label, metric, and explanation avoids technical or statistical jargon—speaking in terms of "chance of falling behind," attendance, and coursework rather than model terminology.

## Colors

The palette pairs a single vibrant cyan accent (`#06B6D4`) with calm, cool-neutral surfaces so advisors can scan risk levels without visual fatigue. Risk colors (`#EF4444` High, `#F59E0B` Medium, `#22C55E` Low) are reserved strictly for student risk status indicators, badges, and progress bars—never used decoratively.

- **Cyan Accent (`cyan-accent`):** `#06B6D4` used for active navigation highlights, focus rings, key interactive highlights, and primary brand markers.
- **Primary (`primary`):** Accessible deep teal-cyan in light mode (`#206777`) and soft luminous cyan in dark mode (`#9ECEDC`) for primary buttons and interactive text links, guaranteeing WCAG AA contrast.
- **Risk Statuses:** High risk (`#EF4444`), Medium risk (`#F59E0B`), and Low risk (`#22C55E`) fills for status dots and bars, paired with accessible container and text tokens in both light and dark modes.

```yaml
colors:
  cyan-accent: "#06B6D4"
  on-cyan-accent: "#001F26"
  risk-high-fill: "#EF4444"
  risk-medium-fill: "#F59E0B"
  risk-low-fill: "#22C55E"
  light:
    primary: "#206777"
    on-primary: "#EFFBFF"
    primary-container: "#9DDEF1"
    on-primary-container: "#00515F"
    secondary: "#4C6369"
    on-secondary: "#EFFBFF"
    secondary-container: "#CEE7EF"
    on-secondary-container: "#3E555C"
    surface: "#F6FAFB"
    surface-dim: "#D2DCDF"
    surface-bright: "#FFFFFF"
    surface-container-lowest: "#FFFFFF"
    surface-container-low: "#EFF4F7"
    surface-container: "#E8EFF2"
    surface-container-high: "#E1E9EC"
    surface-container-highest: "#DAE4E8"
    on-surface: "#2B3437"
    on-surface-variant: "#576164"
    outline: "#737C80"
    outline-variant: "#CBD5D9"
    risk-high: "#B91A24"
    on-risk-high: "#FFFFFF"
    risk-high-container: "#FFDAD7"
    on-risk-high-container: "#410004"
    risk-medium: "#855300"
    on-risk-medium: "#FFFFFF"
    risk-medium-container: "#FFDDB8"
    on-risk-medium-container: "#2A1700"
    risk-low: "#006E2F"
    on-risk-low: "#FFFFFF"
    risk-low-container: "#D3F9DC"
    on-risk-low-container: "#002109"
    error: "#A83836"
    on-error: "#FFF7F6"
    error-container: "#FFDAD7"
    on-error-container: "#6E0A12"
  dark:
    primary: "#9ECEDC"
    on-primary: "#114652"
    primary-container: "#285965"
    on-primary-container: "#BAEBF9"
    secondary: "#B2CBD2"
    on-secondary: "#2D444A"
    secondary-container: "#283F45"
    on-secondary-container: "#ABC3CB"
    surface: "#0A0F10"
    surface-dim: "#0A0F10"
    surface-bright: "#242E30"
    surface-container-lowest: "#070B0C"
    surface-container-low: "#0E1416"
    surface-container: "#141B1D"
    surface-container-high: "#192123"
    surface-container-highest: "#1E272A"
    on-surface: "#DDE7EB"
    on-surface-variant: "#A3ADB0"
    outline: "#6D777A"
    outline-variant: "#2C3538"
    risk-high: "#FFB3AD"
    on-risk-high: "#68000A"
    risk-high-container: "#5C1418"
    on-risk-high-container: "#FFDAD7"
    risk-medium: "#FFB95F"
    on-risk-medium: "#472A00"
    risk-medium-container: "#4E3000"
    on-risk-medium-container: "#FFDDB8"
    risk-low: "#4AE176"
    on-risk-low: "#003915"
    risk-low-container: "#0B4220"
    on-risk-low-container: "#C5FFC9"
    error: "#FA746F"
    on-error: "#490006"
    error-container: "#871F21"
    on-error-container: "#FF9993"
```

## Typography

Typography pairs **Red Hat Text** for friendly, geometric headings with **Radio Canada Big** for highly legible body copy and **Fira Code** for tabular student IDs and numerical metrics. Every heading larger than `32px` includes a `-mobile` counterpart.

```yaml
typography:
  display-lg:
    fontFamily: "Red Hat Text"
    fontSize: 36px
    fontWeight: 700
    lineHeight: 44px
    letterSpacing: -0.5px
  display-lg-mobile:
    fontFamily: "Red Hat Text"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 36px
    letterSpacing: -0.25px
  headline-lg:
    fontFamily: "Red Hat Text"
    fontSize: 28px
    fontWeight: 700
    lineHeight: 36px
    letterSpacing: -0.25px
  headline-md:
    fontFamily: "Red Hat Text"
    fontSize: 22px
    fontWeight: 600
    lineHeight: 28px
    letterSpacing: -0.15px
  headline-sm:
    fontFamily: "Red Hat Text"
    fontSize: 18px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  title-md:
    fontFamily: "Radio Canada Big"
    fontSize: 16px
    fontWeight: 600
    lineHeight: 24px
    letterSpacing: 0px
  body-lg:
    fontFamily: "Radio Canada Big"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: 0px
  body-md:
    fontFamily: "Radio Canada Big"
    fontSize: 14px
    fontWeight: 400
    lineHeight: 20px
    letterSpacing: 0px
  body-sm:
    fontFamily: "Radio Canada Big"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 18px
    letterSpacing: 0px
  label-lg:
    fontFamily: "Radio Canada Big"
    fontSize: 14px
    fontWeight: 600
    lineHeight: 20px
    letterSpacing: 0.1px
  label-md:
    fontFamily: "Radio Canada Big"
    fontSize: 12px
    fontWeight: 600
    lineHeight: 16px
    letterSpacing: 0.2px
  label-sm:
    fontFamily: "Radio Canada Big"
    fontSize: 11px
    fontWeight: 500
    lineHeight: 14px
    letterSpacing: 0.25px
  mono-sm:
    fontFamily: "Fira Code"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
    letterSpacing: 0px
```

## Layout & Spacing

The dashboard uses a **Fixed-Max-Width Grid** (`max-w-[1280px]` centered) with generous breathing room (`32px` page padding, `24px` card gaps, `24px` internal card padding) so advisors can scan student priorities without crowding. A clean 12-column CSS grid organizes top summary cards and the two-column main workspace (priority student list on the left, plain-language "Why & What to do" detail panel on the right).

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 16px
  gutter-lg: 24px
  gutter-xl: 32px
  section: 40px
  page-margin: 32px
```

## Elevation & Depth

Hierarchy relies on **tonal surface layering** paired with **subtle hairline outlines** (`outline-variant`) and very soft, diffused ambient shadows in light mode. In dark mode, elevation steps outward from deep slate-charcoal (`#0A0F10`) to elevated card containers (`#141B1D` and `#192123`), avoiding pure black `#000000` to prevent text halation.

## Shapes

Cards, panels, and interactive controls use generous, friendly corner radii (`16px` for cards, `12px` for nested reason blocks, `9999px` pill shapes for risk badges and navigation active states).

```yaml
rounded:
  sm: 6px
  DEFAULT: 10px
  md: 12px
  lg: 16px
  xl: 24px
  full: 9999px
```

## Motion & Micro-interaction

Transitions are calm, responsive, and understated. Hover and focus states respond in `150ms` using `ease-out`; panels and detail drawers settle smoothly over `220ms`. Nothing loops or pulses decoratively.

```yaml
motion:
  state-change:
    duration: 150ms
    delay: 0ms
    timingFunction: ease-out
  surface-enter:
    duration: 220ms
    delay: 0ms
    timingFunction: cubic-bezier(0.2, 0, 0, 1)
```

## Voice & Content Strategy

- **Tone of voice:** Warm, supportive, plain-spoken, and reassuring—like a thoughtful colleague summarizing what matters today.
- **Capitalisation:** Sentence case for headings, card titles, button labels, and explanations; title case for top-level navigation items (`Overview`, `Students`, `Action Queue`, `Ask Assistant`, `Trust & Fairness`).
- **Terminology (No Jargon):** Always use plain words such as `"chance of falling behind"`, `"recent attendance"`, `"missing assignments"`, `"grade trend"`, and `"recommended next step"`. Never use technical ML or statistical terms like `"SHAP"`, `"ROC-AUC"`, `"precision"`, `"recall"`, `"feature importance"`, or `"logit"`.
- **Action labels:** Clear verb phrases naming the supportive outcome, such as `"Send check-in message"`, `"Schedule 15-min meeting"`, `"Share study plan"`, or `"Mark as contacted"`.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Badge** → `@components/badge.html` — `badge-numeric`, `badge-dot`
- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Card** → `@components/card.html` — `card-elevated`, `card-action`, `card-interactive`, `card-interactive-2`
- **Tabs** → `@components/tabs.html` — `tabs-horizontal`, `tabs-with-icon`
