const { Plugin, ItemView, MarkdownView, TFile, moment } = require("obsidian");

const VIEW_TYPE = "okf-raw-assets-view";
const IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"];
const PREVIEW_CLASS = "okf-raw-assets-inline";
const REFRESH_DEBOUNCE_MS = 120;

const STRINGS = {
  en: {
    viewTitle: "OKF Assets",
    ribbonTitle: "OKF Raw Assets: Open preview panel",
    commandName: "Open raw assets preview panel",
    inlineHeading: "Reference figures (raw://)",
    paneHeadingSuffix: "assets",
    emptyNoFile: "Open a note to preview attached raw:// images.",
    emptyNoAssets: "No raw:// image attachments in sources[].resource.",
    missingPrefix: "File not found: ",
  },
  zh: {
    viewTitle: "OKF 参考图",
    ribbonTitle: "OKF Raw Assets: 打开参考图预览面板",
    commandName: "打开参考图预览面板",
    inlineHeading: "参考图预览（raw://）",
    paneHeadingSuffix: "参考图",
    emptyNoFile: "打开一张卡片以预览参考图",
    emptyNoAssets: "当前卡片未在 sources[].resource 中挂载 raw:// 图片",
    missingPrefix: "未找到文件：",
  },
};

function getStrings() {
  const locale = typeof moment?.locale === "function" ? moment.locale() : "en";
  return String(locale || "en").toLowerCase().startsWith("zh")
    ? STRINGS.zh
    : STRINGS.en;
}

function isSafeRawPath(rel) {
  if (!rel || typeof rel !== "string") return false;
  if (rel.startsWith("/") || rel.includes("\\")) return false;
  return rel.split("/").every((part) => part && part !== "." && part !== "..");
}

function getImageSources(app, file) {
  if (!file) return [];
  const cache = app.metadataCache.getFileCache(file);
  const sources = cache?.frontmatter?.sources;
  if (!Array.isArray(sources)) return [];

  const seen = new Set();
  const results = [];
  for (const entry of sources) {
    if (!entry || typeof entry !== "object") continue;
    const resource = typeof entry.resource === "string" ? entry.resource.trim() : "";
    if (!resource.startsWith("raw://")) continue;

    const rawRel = resource.slice("raw://".length);
    if (!isSafeRawPath(rawRel)) continue;
    const lower = rawRel.toLowerCase();
    if (!IMAGE_EXTS.some((ext) => lower.endsWith(ext))) continue;

    const vaultPath = `raw/${rawRel}`;
    if (seen.has(vaultPath)) continue;
    seen.add(vaultPath);

    const abstract = app.vault.getAbstractFileByPath(vaultPath);
    const exists = abstract instanceof TFile;
    const fileName = rawRel.split("/").pop();
    results.push({
      id: typeof entry.id === "string" ? entry.id : fileName,
      resource,
      vaultPath,
      fileName,
      file: exists ? abstract : null,
      src: exists ? app.vault.getResourcePath(abstract) : null,
    });
  }
  return results;
}

function openLightbox(item) {
  const overlay = document.body.createDiv({ cls: "okf-raw-lightbox" });
  const close = () => {
    overlay.remove();
    window.removeEventListener("keydown", onKey);
  };
  const onKey = (e) => {
    if (e.key === "Escape") close();
  };
  overlay.addEventListener("click", (e) => {
    if (e.target === overlay) close();
  });
  window.addEventListener("keydown", onKey);

  const img = overlay.createEl("img", {
    attr: { src: item.src, alt: item.id },
  });
  img.addEventListener("click", close);
  overlay.createDiv({
    cls: "okf-raw-lightbox-caption",
    text: `${item.id} · ${item.vaultPath}`,
  });
}

function renderGallery(app, container, items, titleText, t) {
  container.empty();
  const header = container.createDiv({ cls: "okf-raw-assets-header" });
  header.createSpan({ cls: "okf-raw-assets-title", text: titleText });
  header.createSpan({
    cls: "okf-raw-assets-count",
    text: `${items.length}`,
  });

  const grid = container.createDiv({ cls: "okf-raw-assets-grid" });
  for (const item of items) {
    const card = grid.createDiv({ cls: "okf-raw-assets-card" });
    if (item.src) {
      const imgWrap = card.createDiv({ cls: "okf-raw-assets-img-wrap" });
      const img = imgWrap.createEl("img", {
        cls: "okf-raw-assets-img",
        attr: { src: item.src, alt: item.id, loading: "lazy" },
      });
      img.addEventListener("click", () => openLightbox(item));
    } else {
      card.createDiv({
        cls: "okf-raw-assets-missing",
        text: `${t.missingPrefix}${item.vaultPath}`,
      });
    }
    const meta = card.createDiv({ cls: "okf-raw-assets-meta" });
    meta.createDiv({ cls: "okf-raw-assets-id", text: item.id });
    if (item.file) {
      const link = meta.createEl("a", {
        cls: "okf-raw-assets-link",
        text: item.fileName,
        attr: { href: "#" },
      });
      link.addEventListener("click", (e) => {
        e.preventDefault();
        app.workspace.getLeaf("tab").openFile(item.file);
      });
    } else {
      meta.createDiv({ cls: "okf-raw-assets-path", text: item.fileName });
    }
  }
}

class OkfRawAssetsView extends ItemView {
  constructor(leaf, plugin) {
    super(leaf);
    this.plugin = plugin;
  }

  getViewType() {
    return VIEW_TYPE;
  }

  getDisplayText() {
    return getStrings().viewTitle;
  }

  getIcon() {
    return "image";
  }

  async onOpen() {
    this.contentEl.empty();
    this.contentEl.addClass("okf-raw-assets-pane");
    this.refresh();
  }

  refresh() {
    const t = getStrings();
    const el = this.contentEl;
    el.empty();
    const file = this.app.workspace.getActiveFile();
    if (!file) {
      el.createDiv({ cls: "okf-raw-assets-empty", text: t.emptyNoFile });
      return;
    }
    const items = getImageSources(this.app, file);
    if (items.length === 0) {
      el.createDiv({ cls: "okf-raw-assets-empty", text: t.emptyNoAssets });
      return;
    }
    renderGallery(this.app, el, items, `${file.basename} ${t.paneHeadingSuffix}`, t);
  }
}

module.exports = class OkfRawAssetsPlugin extends Plugin {
  async onload() {
    this._refreshTimer = null;
    const t = getStrings();

    this.registerView(VIEW_TYPE, (leaf) => new OkfRawAssetsView(leaf, this));

    this.addRibbonIcon("image", t.ribbonTitle, () => {
      this.activateSidebarView();
    });

    this.addCommand({
      id: "open-okf-raw-assets-view",
      name: t.commandName,
      callback: () => this.activateSidebarView(),
    });

    this.registerEvent(
      this.app.workspace.on("active-leaf-change", () => this.scheduleRefresh())
    );
    this.registerEvent(
      this.app.workspace.on("layout-change", () => this.scheduleRefresh())
    );
    this.registerEvent(
      this.app.metadataCache.on("changed", (file) => {
        const active = this.app.workspace.getActiveFile();
        if (active && file && active.path === file.path) {
          this.scheduleRefresh();
        }
      })
    );

    this.app.workspace.onLayoutReady(() => this.refreshAll());
  }

  onunload() {
    if (this._refreshTimer !== null) {
      window.clearTimeout(this._refreshTimer);
      this._refreshTimer = null;
    }
    document.querySelectorAll(`.${PREVIEW_CLASS}`).forEach((el) => el.remove());
  }

  scheduleRefresh() {
    if (this._refreshTimer !== null) {
      window.clearTimeout(this._refreshTimer);
    }
    this._refreshTimer = window.setTimeout(() => {
      this._refreshTimer = null;
      this.refreshAll();
    }, REFRESH_DEBOUNCE_MS);
  }

  async activateSidebarView() {
    const { workspace } = this.app;
    let leaf = workspace.getLeavesOfType(VIEW_TYPE)[0];
    if (!leaf) {
      leaf = workspace.getRightLeaf(false);
      await leaf.setViewState({ type: VIEW_TYPE, active: true });
    }
    workspace.revealLeaf(leaf);
    if (leaf.view instanceof OkfRawAssetsView) {
      leaf.view.refresh();
    }
  }

  refreshAll() {
    const t = getStrings();
    this.app.workspace.getLeavesOfType(VIEW_TYPE).forEach((leaf) => {
      if (leaf.view instanceof OkfRawAssetsView) {
        leaf.view.refresh();
      }
    });

    this.app.workspace.iterateAllLeaves((leaf) => {
      const view = leaf.view;
      if (!(view instanceof MarkdownView) || !view.file) return;
      const previewEl = view.contentEl.querySelector(".markdown-preview-sizer");
      if (!previewEl) return;

      const existing = previewEl.querySelector(`.${PREVIEW_CLASS}`);
      const items = getImageSources(this.app, view.file);
      if (items.length === 0) {
        if (existing) existing.remove();
        return;
      }

      const key = items.map((i) => `${i.id}:${i.vaultPath}:${i.src ? 1 : 0}`).join("|");
      if (existing && existing.getAttribute("data-okf-key") === key) {
        return;
      }
      if (existing) existing.remove();

      const box = previewEl.createDiv({
        cls: PREVIEW_CLASS,
        attr: { "data-okf-key": key },
      });
      renderGallery(this.app, box, items, t.inlineHeading, t);
    });
  }
};
