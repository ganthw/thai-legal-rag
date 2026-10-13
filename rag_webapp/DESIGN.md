---
name: Synthetix Light
colors:
  surface: '#f7f9fb'
  surface-dim: '#d8dadc'
  surface-bright: '#f7f9fb'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f2f4f6'
  surface-container: '#eceef0'
  surface-container-high: '#e6e8ea'
  surface-container-highest: '#e0e3e5'
  on-surface: '#191c1e'
  on-surface-variant: '#434655'
  inverse-surface: '#2d3133'
  inverse-on-surface: '#eff1f3'
  outline: '#737686'
  outline-variant: '#c3c6d7'
  surface-tint: '#0053db'
  primary: '#004ac6'
  on-primary: '#ffffff'
  primary-container: '#2563eb'
  on-primary-container: '#eeefff'
  inverse-primary: '#b4c5ff'
  secondary: '#505f76'
  on-secondary: '#ffffff'
  secondary-container: '#d0e1fb'
  on-secondary-container: '#54647a'
  tertiary: '#943700'
  on-tertiary: '#ffffff'
  tertiary-container: '#bc4800'
  on-tertiary-container: '#ffede6'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#dbe1ff'
  primary-fixed-dim: '#b4c5ff'
  on-primary-fixed: '#00174b'
  on-primary-fixed-variant: '#003ea8'
  secondary-fixed: '#d3e4fe'
  secondary-fixed-dim: '#b7c8e1'
  on-secondary-fixed: '#0b1c30'
  on-secondary-fixed-variant: '#38485d'
  tertiary-fixed: '#ffdbcd'
  tertiary-fixed-dim: '#ffb596'
  on-tertiary-fixed: '#360f00'
  on-tertiary-fixed-variant: '#7d2d00'
  background: '#f7f9fb'
  on-background: '#191c1e'
  surface-variant: '#e0e3e5'
  surface-card: '#ffffff'
  surface-border: '#e2e8f0'
  status-success: '#10b981'
  status-error: '#ef4444'
  data-viz-purple: '#8b5cf6'
  data-viz-cyan: '#06b6d4'
typography:
  display-lg:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  headline-md:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  label-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
  label-sm:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.05em
  mono-md:
    fontFamily: Courier Prime
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  unit: 4px
  gutter: 24px
  margin-page: 40px
  card-padding: 20px
  container-max-width: 1440px
---

## Brand & Style

The brand identity is rooted in precision, technical clarity, and high-performance computation. It targets developers and AI researchers who require a workspace that feels like a professional laboratory—clean, organized, and devoid of visual noise.

The design style is **Corporate Modern with a Minimalist lean**. It prioritizes information density and legible data visualization. By moving away from dark-mode tech tropes, this design system utilizes a "Bright Technical" aesthetic: heavy white space, razor-sharp alignment, and high-contrast accents that guide the eye toward critical performance metrics and model benchmarks. The emotional response is one of reliability, intellectual rigor, and transparency.

## Colors

The palette transitions the brand's core blue from a glowing dark-mode accent to a high-contrast functional tool. The primary blue (#2563eb) is slightly deepened for optimal accessibility and legibility against white backgrounds.

- **Primary:** Used for primary actions, active navigation states, and focus indicators.
- **Secondary:** A neutral slate used for secondary information, meta-data, and icons.
- **Neutral:** A foundation of pure white (#FFFFFF) for surfaces and a very light gray (#F8FAFC) for background separation.
- **Named Colors:** The "surface-border" is the most critical token, used to define structural hierarchy in the absence of heavy shadows. Status colors are saturated to remain visible at small sizes in tabular data.

## Typography

The typography system utilizes **Inter** for all functional UI elements due to its exceptional legibility in data-heavy environments. A monospaced font (Courier Prime) is introduced specifically for model parameters, CLI snippets, and raw JSON outputs.

Headlines use tighter letter spacing and heavier weights to create a strong visual anchor. Labels and small metadata (label-sm) are frequently set in uppercase with increased letter spacing to differentiate them from body text without relying on color or size increases.

## Layout & Spacing

This design system uses a **fixed-fluid hybrid grid**. Content is contained within a max-width of 1440px for desktop viewing to maintain line-length readability.

- **Grid:** A 12-column grid system is used for the main dashboard dashboard layout.
- **Rhythm:** An 8px base unit (2x the 4px unit) governs all vertical and horizontal spacing.
- **Mobile:** Margins scale down to 16px. Cards become full-width with reduced internal padding. 
- **Density:** High-density views (like model comparison tables) switch to a 4px unit for tighter row heights, maximizing the amount of visible data above the fold.

## Elevation & Depth

In this light-themed technical dashboard, depth is communicated through **Low-contrast outlines** and **Ambient shadows** rather than color shifts.

- **Level 0 (Background):** #F8FAFC. The canvas on which all elements sit.
- **Level 1 (Cards/Containers):** Pure white surface with a 1px border (#E2E8F0). No shadow.
- **Level 2 (Active/Hover):** Pure white surface with a 1px border (#CBD5E1) and a subtle, diffused shadow: `0 4px 6px -1px rgba(0, 0, 0, 0.05)`.
- **Level 3 (Overlays/Modals):** Pure white surface with a distinct shadow to separate from the dashboard: `0 20px 25px -5px rgba(0, 0, 0, 0.1)`.

Backdrop blurs (12px) are used sparingly for navigation bars to maintain context while ensuring text legibility.

## Shapes

The shape language is **Soft (0.25rem)**. This slight rounding provides a modern, approachable feel while maintaining the rigid, structural integrity required for a technical tool. 

- **Standard Buttons & Inputs:** 0.25rem (4px).
- **Cards:** 0.5rem (8px).
- **Data Tags/Chips:** Full pill-shape (999px) to distinguish them clearly from interactive buttons.
- **Selection States:** Use a 2px stroke instead of a filled background for a lighter, "technical drawing" appearance.

## Components

### Buttons
Primary buttons use the brand blue with white text. Secondary buttons use a white background with the `surface-border` stroke and secondary text color. Action icons within buttons should use a slightly lighter weight to feel precise.

### Cards
Dashboard cards are the primary container. They must feature a 1px border (#E2E8F0). Headers within cards should have a subtle bottom border to separate the title from the content.

### Inputs & Selects
Inputs use a white background and the standard 1px border. On focus, the border color changes to the primary blue with a 2px "glow" (outline-offset).

### Chips & Badges
Badges for model status (e.g., "Ready", "Running", "Offline") use a low-saturation background of the status color with high-saturation text to ensure high contrast without overwhelming the dashboard.

### Data Tables
Tables should avoid vertical borders. Use horizontal dividers only (#F1F5F9). Alternate row striping is discouraged; instead, use high-contrast row highlighting on hover.

### Progress Indicators
For AI model loading or comparison processing, use thin (4px) linear progress bars in the primary blue, emphasizing the "technical" precision of the tool.