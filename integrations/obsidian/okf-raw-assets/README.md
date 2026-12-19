# OKF Raw Assets Preview (Obsidian companion plugin)

A zero-build local Obsidian plugin that renders `raw://` image attachments
declared in OKF v0.3 frontmatter `sources[].resource` — keeping `wiki/` pure
Markdown without `![](../../raw/...)` links that escape the bundle root.

## Features

- Reads `sources[].resource` (`raw://...`) for `.png`, `.jpg`, `.jpeg`, `.webp`,
  `.svg`, and `.gif` attachments with path-traversal protection.
- Appends a **Reference figures** gallery at the bottom of Reading View when a
  note declares image sources.
- Provides a right-sidebar panel (ribbon icon or command palette:
  `Open raw assets preview panel`) that follows the active note in editing mode.
- Click any image to open a lightbox (`Esc` or click backdrop to close); click
  the filename to open the underlying file in a new tab.
- Zero build step (`manifest.json`, `main.js`, `styles.css` only) and automatic
  English / Chinese UI strings based on Obsidian's `moment.locale()`.

## Installation

> **Prerequisite:** Open your **vault root** (the directory containing `wiki/`
> and `raw/`) in Obsidian — not `wiki/` itself.

1. Copy this directory into your vault:
   ```bash
   cp -R integrations/obsidian/okf-raw-assets /path/to/your-vault/.obsidian/plugins/
   ```
2. In Obsidian, go to **Settings → Community plugins** (turn off Restricted
   mode if needed), refresh the list, and enable **OKF Raw Assets Preview**.
3. Open any note whose frontmatter lists a `raw://` image under `sources`.
