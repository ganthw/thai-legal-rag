// Tailwind config for rag_webapp's page (moved here from the inline CDN config in index.html).
// Build: `npm run build` in this folder -> ../static/app.css (committed; the server needs no Node).
module.exports = {
  // every file that writes class names, including the ones built as JS strings
  content: ["../index.html", "../admin.html", "../static/js/**/*.js"],
  darkMode: "class",
  // hover: styles only on devices that can hover, so a tap doesn't leave buttons stuck in hover colour
  future: { hoverOnlyWhenSupported: true },
  theme: {
    "extend": {
      "colors": {
        "status-success": "rgb(var(--c-status-success) / <alpha-value>)",
        "surface-border": "rgb(var(--c-surface-border) / <alpha-value>)",
        "on-surface-variant": "rgb(var(--c-on-surface-variant) / <alpha-value>)",
        "on-primary": "rgb(var(--c-on-primary) / <alpha-value>)",
        "secondary-container": "rgb(var(--c-secondary-container) / <alpha-value>)",
        "background": "rgb(var(--c-background) / <alpha-value>)",
        "error": "rgb(var(--c-error) / <alpha-value>)",
        "on-tertiary-fixed": "rgb(var(--c-on-tertiary-fixed) / <alpha-value>)",
        "tertiary-fixed-dim": "rgb(var(--c-tertiary-fixed-dim) / <alpha-value>)",
        "on-secondary-container": "rgb(var(--c-on-secondary-container) / <alpha-value>)",
        "surface-card": "rgb(var(--c-surface-card) / <alpha-value>)",
        "tertiary-fixed": "rgb(var(--c-tertiary-fixed) / <alpha-value>)",
        "secondary-fixed": "rgb(var(--c-secondary-fixed) / <alpha-value>)",
        "surface-bright": "rgb(var(--c-surface-bright) / <alpha-value>)",
        "inverse-surface": "rgb(var(--c-inverse-surface) / <alpha-value>)",
        "on-primary-fixed-variant": "rgb(var(--c-on-primary-fixed-variant) / <alpha-value>)",
        "on-error": "rgb(var(--c-on-error) / <alpha-value>)",
        "primary-fixed-dim": "rgb(var(--c-primary-fixed-dim) / <alpha-value>)",
        "tertiary-container": "rgb(var(--c-tertiary-container) / <alpha-value>)",
        "on-primary-container": "rgb(var(--c-on-primary-container) / <alpha-value>)",
        "surface": "rgb(var(--c-surface) / <alpha-value>)",
        "on-tertiary-container": "rgb(var(--c-on-tertiary-container) / <alpha-value>)",
        "surface-container-lowest": "rgb(var(--c-surface-container-lowest) / <alpha-value>)",
        "secondary": "rgb(var(--c-secondary) / <alpha-value>)",
        "on-error-container": "rgb(var(--c-on-error-container) / <alpha-value>)",
        "secondary-fixed-dim": "rgb(var(--c-secondary-fixed-dim) / <alpha-value>)",
        "primary-container": "rgb(var(--c-primary-container) / <alpha-value>)",
        "outline-variant": "rgb(var(--c-outline-variant) / <alpha-value>)",
        "inverse-primary": "rgb(var(--c-inverse-primary) / <alpha-value>)",
        "primary": "rgb(var(--c-primary) / <alpha-value>)",
        "on-background": "rgb(var(--c-on-background) / <alpha-value>)",
        "data-viz-purple": "rgb(var(--c-data-viz-purple) / <alpha-value>)",
        "surface-container-highest": "rgb(var(--c-surface-container-highest) / <alpha-value>)",
        "on-tertiary-fixed-variant": "rgb(var(--c-on-tertiary-fixed-variant) / <alpha-value>)",
        "surface-container-low": "rgb(var(--c-surface-container-low) / <alpha-value>)",
        "on-secondary": "rgb(var(--c-on-secondary) / <alpha-value>)",
        "on-surface": "rgb(var(--c-on-surface) / <alpha-value>)",
        "outline": "rgb(var(--c-outline) / <alpha-value>)",
        "on-secondary-fixed": "rgb(var(--c-on-secondary-fixed) / <alpha-value>)",
        "on-tertiary": "rgb(var(--c-on-tertiary) / <alpha-value>)",
        "on-primary-fixed": "rgb(var(--c-on-primary-fixed) / <alpha-value>)",
        "surface-variant": "rgb(var(--c-surface-variant) / <alpha-value>)",
        "surface-dim": "rgb(var(--c-surface-dim) / <alpha-value>)",
        "inverse-on-surface": "rgb(var(--c-inverse-on-surface) / <alpha-value>)",
        "error-container": "rgb(var(--c-error-container) / <alpha-value>)",
        "surface-container": "rgb(var(--c-surface-container) / <alpha-value>)",
        "status-error": "rgb(var(--c-status-error) / <alpha-value>)",
        "surface-container-high": "rgb(var(--c-surface-container-high) / <alpha-value>)",
        "tertiary": "rgb(var(--c-tertiary) / <alpha-value>)",
        "surface-tint": "rgb(var(--c-surface-tint) / <alpha-value>)",
        "data-viz-cyan": "rgb(var(--c-data-viz-cyan) / <alpha-value>)",
        "on-secondary-fixed-variant": "rgb(var(--c-on-secondary-fixed-variant) / <alpha-value>)",
        "primary-fixed": "rgb(var(--c-primary-fixed) / <alpha-value>)"
      },
      "borderRadius": {
        "DEFAULT": "0.125rem",
        "lg": "0.25rem",
        "xl": "0.5rem",
        "full": "0.75rem"
      },
      "spacing": {
        "margin-page": "40px",
        "card-padding": "20px",
        "gutter": "24px",
        "container-max-width": "1440px",
        "unit": "4px",
        "margin-mobile": "16px",
        "margin-desktop": "32px",
        "container-max": "1440px"
      },
      "fontFamily": {
        "display-lg": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "body-lg": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "mono-md": [
          "Courier Prime",
          "IBM Plex Sans Thai",
          "monospace"
        ],
        "label-sm": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "headline-lg-mobile": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "label-md": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "body-md": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "headline-lg": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "headline-md": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "body-base": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "body-sm": [
          "Inter",
          "IBM Plex Sans Thai",
          "sans-serif"
        ],
        "label-caps": [
          "JetBrains Mono",
          "IBM Plex Sans Thai",
          "monospace"
        ],
        "code-base": [
          "JetBrains Mono",
          "IBM Plex Sans Thai",
          "monospace"
        ]
      },
      "fontSize": {
        "display-lg": [
          "48px",
          {
            "lineHeight": "56px",
            "letterSpacing": "-0.02em",
            "fontWeight": "700"
          }
        ],
        "body-lg": [
          "18px",
          {
            "lineHeight": "28px",
            "fontWeight": "400"
          }
        ],
        "mono-md": [
          "14px",
          {
            "lineHeight": "20px",
            "fontWeight": "400"
          }
        ],
        "label-sm": [
          "12px",
          {
            "lineHeight": "16px",
            "letterSpacing": "0.05em",
            "fontWeight": "600"
          }
        ],
        "headline-lg-mobile": [
          "24px",
          {
            "lineHeight": "32px",
            "fontWeight": "600"
          }
        ],
        "label-md": [
          "14px",
          {
            "lineHeight": "20px",
            "fontWeight": "500"
          }
        ],
        "body-md": [
          "16px",
          {
            "lineHeight": "24px",
            "fontWeight": "400"
          }
        ],
        "headline-lg": [
          "32px",
          {
            "lineHeight": "40px",
            "letterSpacing": "-0.01em",
            "fontWeight": "600"
          }
        ],
        "headline-md": [
          "24px",
          {
            "lineHeight": "32px",
            "fontWeight": "600"
          }
        ],
        "body-base": [
          "16px",
          {
            "lineHeight": "1.6",
            "fontWeight": "400"
          }
        ],
        "body-sm": [
          "14px",
          {
            "lineHeight": "1.5",
            "fontWeight": "400"
          }
        ],
        "label-caps": [
          "12px",
          {
            "lineHeight": "1",
            "letterSpacing": "0.05em",
            "fontWeight": "600"
          }
        ],
        "code-base": [
          "14px",
          {
            "lineHeight": "1.5",
            "fontWeight": "500"
          }
        ]
      }
    }
  },
  plugins: [require("@tailwindcss/forms"), require("@tailwindcss/container-queries")],
};
