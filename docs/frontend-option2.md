# Option 2 frontend

Crosslingual / Sanskrit Retrieval Lab is a React and TypeScript application.
Routes: Retrieval (/), Experiments (/experiments), Further study (/study), Dataset (/dataset), Methodology (/methodology).
Unknown URLs show a not-found view.

The typed API client calls /api/option2 endpoints. Search supports original, windowed and English translation-assisted modes.
Results show original passages, attributed translations and source links.
Metrics are loaded from actual saved experiments; exports preserve the returned results.
Optional explanations are labelled interpretations, not verified translations.

Responsive navigation, labelled forms, keyboard focus, loading/error states and reduced motion are supported.
Vitest covers components; Playwright covers retrieval, saved metrics, exports and navigation.
