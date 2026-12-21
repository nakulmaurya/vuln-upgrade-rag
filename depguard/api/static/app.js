/* DepGuard frontend — vanilla JS, no build step, no external resources.
   All API/user data is rendered with createElement + textContent (never innerHTML). */
(function () {
  "use strict";

  var DEFAULT_FILENAME = "requirements.txt";
  var MAX_CONTENT_BYTES = 262144; /* 256 KiB */

  var STATUS_META = {
    UPGRADE_REQUIRED: { label: "Upgrade required", tone: "danger", badge: "badge-danger" },
    SAFE: { label: "Safe", tone: "success", badge: "badge-success" },
    ABSTAINED_NO_EVIDENCE: { label: "Abstained", tone: "neutral", badge: "badge-neutral" },
    UNINDEXED_CHANGELOG: { label: "Not indexed", tone: "violet", badge: "badge-violet" }
  };

  var STATUS_ORDER = [
    "UPGRADE_REQUIRED",
    "SAFE",
    "ABSTAINED_NO_EVIDENCE",
    "UNINDEXED_CHANGELOG"
  ];

  var STATUS_SUMMARY_LABEL = {
    UPGRADE_REQUIRED: "upgrade required",
    SAFE: "safe",
    ABSTAINED_NO_EVIDENCE: "abstained",
    UNINDEXED_CHANGELOG: "unindexed changelog"
  };

  var STATUS_MESSAGE = {
    UPGRADE_REQUIRED: {
      text: "No breaking-change evidence found in retrieved changelog excerpts.",
      tone: ""
    },
    SAFE: {
      text: "No known vulnerabilities for this pinned version.",
      tone: ""
    },
    ABSTAINED_NO_EVIDENCE: {
      text: "Vulnerable, but the retrieved changelog excerpts did not contain trustworthy breaking-change evidence. DepGuard abstains rather than guess — review the release notes manually.",
      tone: "is-warn"
    },
    UNINDEXED_CHANGELOG: {
      text: "This package's changelog is not indexed yet. CVEs are still reported, but breaking changes cannot be checked.",
      tone: "is-violet"
    }
  };

  var SEVERITY_META = {
    breaking: { label: "Breaking", badge: "badge-danger" },
    deprecation: { label: "Deprecation", badge: "badge-warn" },
    behavior_change: { label: "Behavior change", badge: "badge-info" }
  };

  var dom = {
    samplesList: document.getElementById("samples-list"),
    samplesNote: document.getElementById("samples-note"),
    form: document.getElementById("manifest-form"),
    filename: document.getElementById("manifest-filename"),
    content: document.getElementById("manifest-content"),
    fileInput: document.getElementById("file-input"),
    analyzeBtn: document.getElementById("analyze-btn"),
    analyzeLabel: document.getElementById("analyze-label"),
    analyzeSpinner: document.getElementById("analyze-spinner"),
    editorMessage: document.getElementById("editor-message"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    errorMeta: document.getElementById("error-meta"),
    resultsStatus: document.getElementById("results-status"),
    resultsCard: document.querySelector(".results-card"),
    resultsEmpty: document.getElementById("results-empty"),
    resultsEmptyText: document.getElementById("results-empty-text"),
    resultsLoading: document.getElementById("results-loading"),
    resultsContent: document.getElementById("results-content"),
    summary: document.getElementById("summary"),
    resultsList: document.getElementById("results-list"),
    telemetry: document.getElementById("telemetry"),
    telemetrySub: document.getElementById("telemetry-sub"),
    telemetryBody: document.getElementById("telemetry-body")
  };

  var state = {
    loading: false,
    samples: [],
    activeSampleId: null
  };

  var DEFAULT_EMPTY_TEXT =
    "Paste a manifest or load a sample, then run an analysis to see CVEs and cited breaking changes.";
  var NO_PINS_TEXT =
    "No pinned dependencies found. Only exact pins like httpx==0.25.0 are checked.";

  /* ---------- small DOM helpers ---------- */

  function h(tag, className, text) {
    var node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function clear(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function str(value) {
    return typeof value === "string" ? value : "";
  }

  function num(value) {
    return typeof value === "number" && isFinite(value) ? value : null;
  }

  function safeHttpUrl(value) {
    if (typeof value !== "string") {
      return null;
    }
    var candidate = value.trim();
    if (!/^https?:\/\//i.test(candidate)) {
      return null;
    }
    try {
      var parsed = new URL(candidate);
      if (parsed.protocol === "http:" || parsed.protocol === "https:") {
        return parsed.href;
      }
    } catch (err) {
      return null;
    }
    return null;
  }

  function plural(count, word) {
    return count + " " + word + (count === 1 ? "" : "s");
  }

  function formatMs(value) {
    var ms = num(value);
    if (ms === null) {
      return "—";
    }
    if (ms >= 1000) {
      return (ms / 1000).toFixed(2) + " s";
    }
    if (ms >= 100) {
      return Math.round(ms) + " ms";
    }
    return ms.toFixed(1) + " ms";
  }

  function formatCost(value) {
    var cost = num(value);
    if (cost === null) {
      return "—";
    }
    if (cost === 0) {
      return "$0.000000";
    }
    if (cost < 0.0001) {
      return "<$0.0001";
    }
    if (cost < 1) {
      return "$" + cost.toFixed(6);
    }
    return "$" + cost.toFixed(2);
  }

  function formatBytes(bytes) {
    if (bytes >= 1024 * 1024) {
      return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }
    if (bytes >= 1024) {
      return Math.round(bytes / 1024) + " KB";
    }
    return bytes + " B";
  }

  function contentByteLength(text) {
    if (typeof TextEncoder === "function") {
      return new TextEncoder().encode(text).length;
    }
    return new Blob([text]).size;
  }

  function pctClass(value, total) {
    if (!(value > 0) || !(total > 0)) {
      return null;
    }
    var pct = Math.round(((value / total) * 100) / 5) * 5;
    pct = Math.max(5, Math.min(100, pct));
    return "pct-" + pct;
  }

  /* ---------- editor state ---------- */

  function setEditorMessage(text, tone) {
    if (!text) {
      dom.editorMessage.textContent = "";
      dom.editorMessage.hidden = true;
      dom.editorMessage.className = "editor-message";
      return;
    }
    dom.editorMessage.textContent = text;
    dom.editorMessage.className = "editor-message" + (tone === "error" ? " is-error" : "");
    dom.editorMessage.hidden = false;
  }

  function updateAnalyzeState() {
    var hasContent = dom.content.value.trim().length > 0;
    dom.analyzeBtn.disabled = state.loading || !hasContent;
    dom.analyzeBtn.setAttribute("aria-disabled", dom.analyzeBtn.disabled ? "true" : "false");
  }

  function setLoading(loading) {
    state.loading = loading;
    dom.analyzeLabel.textContent = loading ? "Analyzing…" : "Analyze manifest";
    dom.analyzeSpinner.hidden = !loading;
    dom.resultsCard.setAttribute("aria-busy", loading ? "true" : "false");
    updateAnalyzeState();
  }

  function clearActiveSample() {
    state.activeSampleId = null;
    var buttons = dom.samplesList.querySelectorAll("button.sample");
    for (var i = 0; i < buttons.length; i += 1) {
      buttons[i].setAttribute("aria-pressed", "false");
    }
  }

  function markActiveSample(sampleId) {
    state.activeSampleId = sampleId;
    var buttons = dom.samplesList.querySelectorAll("button.sample");
    for (var i = 0; i < buttons.length; i += 1) {
      var isActive = buttons[i].getAttribute("data-sample-id") === sampleId;
      buttons[i].setAttribute("aria-pressed", isActive ? "true" : "false");
    }
  }

  /* ---------- API helpers ---------- */

  function makeError(message, requestId, status) {
    return {
      message: message,
      requestId: requestId || "",
      status: status || 0
    };
  }

  function detailToText(detail) {
    if (typeof detail === "string") {
      return detail;
    }
    if (Array.isArray(detail)) {
      var parts = [];
      for (var i = 0; i < detail.length; i += 1) {
        var item = detail[i];
        if (typeof item === "string") {
          parts.push(item);
        } else if (item && typeof item === "object" && typeof item.msg === "string") {
          parts.push(item.msg);
        }
      }
      return parts.join("; ");
    }
    if (detail && typeof detail === "object" && typeof detail.msg === "string") {
      return detail.msg;
    }
    return "";
  }

  function extractApiError(data, status) {
    var message = "";
    var requestId = "";
    if (data && typeof data === "object" && !Array.isArray(data)) {
      var envelope = data.error;
      if (typeof envelope === "string" && envelope) {
        message = envelope;
      } else if (envelope && typeof envelope === "object") {
        if (typeof envelope.message === "string" && envelope.message) {
          message = envelope.message;
        }
        if (typeof envelope.request_id === "string") {
          requestId = envelope.request_id;
        }
        if (!message && typeof envelope.code === "string") {
          message = envelope.code;
        }
      }
      if (!message && data.detail !== undefined) {
        message = detailToText(data.detail);
      }
      if (!requestId && typeof data.request_id === "string") {
        requestId = data.request_id;
      }
    }
    if (!message) {
      message = "The API returned HTTP " + status + " without an error message.";
    }
    return { message: message, requestId: requestId };
  }

  async function requestJSON(url, options) {
    var response;
    try {
      response = await fetch(url, options);
    } catch (err) {
      throw makeError("Could not reach the DepGuard API. Check your connection and try again.", "", 0);
    }

    var raw = "";
    try {
      raw = await response.text();
    } catch (err) {
      raw = "";
    }

    var data = null;
    if (raw) {
      try {
        data = JSON.parse(raw);
      } catch (err) {
        data = null;
      }
    }

    if (!response.ok) {
      var parsed = extractApiError(data, response.status);
      throw makeError(parsed.message, parsed.requestId, response.status);
    }
    if (data === null) {
      throw makeError("The API returned a response that could not be read as JSON.", "", response.status);
    }
    return data;
  }

  /* ---------- samples ---------- */

  function isUsableSample(sample) {
    return Boolean(
      sample &&
        typeof sample === "object" &&
        typeof sample.id === "string" &&
        typeof sample.name === "string" &&
        typeof sample.content === "string"
    );
  }

  function renderSamples(samples) {
    clear(dom.samplesList);
    dom.samplesList.setAttribute("aria-busy", "false");

    if (!samples.length) {
      dom.samplesList.appendChild(
        h("p", "samples-loading", "No samples available — paste or upload a manifest below.")
      );
      return;
    }

    samples.forEach(function (sample) {
      var button = h("button", "sample");
      button.type = "button";
      button.setAttribute("data-sample-id", sample.id);
      button.setAttribute("aria-pressed", "false");
      button.appendChild(h("span", "sample-name", sample.name));
      button.appendChild(h("span", "sample-desc", str(sample.description) || "Load this sample manifest."));

      button.addEventListener("click", function () {
        dom.content.value = sample.content;
        dom.filename.value = str(sample.filename) || DEFAULT_FILENAME;
        setEditorMessage("");
        markActiveSample(sample.id);
        updateAnalyzeState();
        dom.content.focus();
      });

      dom.samplesList.appendChild(button);
    });
  }

  async function loadSamples() {
    try {
      var data = await requestJSON("/v1/samples", {
        headers: { Accept: "application/json" }
      });
      if (!Array.isArray(data)) {
        throw new Error("Unexpected samples payload");
      }
      state.samples = data.filter(isUsableSample);
      dom.samplesNote.textContent = "";
      dom.samplesNote.className = "note";
      renderSamples(state.samples);
    } catch (err) {
      dom.samplesList.setAttribute("aria-busy", "false");
      clear(dom.samplesList);
      dom.samplesList.appendChild(
        h("p", "samples-loading", "Samples could not be loaded. Paste or upload a manifest to continue.")
      );
      dom.samplesNote.textContent = "Samples unavailable";
      dom.samplesNote.className = "note is-warning";
    }
  }

  /* ---------- file upload ---------- */

  function handleFile(file) {
    if (!file) {
      return;
    }
    var reader = new FileReader();

    reader.onload = function () {
      var text = typeof reader.result === "string" ? reader.result : "";
      dom.content.value = text;
      dom.filename.value = file.name || DEFAULT_FILENAME;
      clearActiveSample();
      setEditorMessage("");
      if (file.size > MAX_CONTENT_BYTES) {
        setEditorMessage(
          "This file is " + formatBytes(file.size) + ". The limit is 256 KB (262,144 bytes) — trim it before analyzing.",
          "error"
        );
      }
      updateAnalyzeState();
    };

    reader.onerror = function () {
      setEditorMessage("That file could not be read. Try another file or paste the manifest.", "error");
    };

    reader.readAsText(file);
  }

  /* ---------- rendering ---------- */

  function renderSummary(packages, telemetry) {
    clear(dom.summary);

    var counts = {};
    STATUS_ORDER.forEach(function (status) {
      counts[status] = 0;
    });
    packages.forEach(function (pkg) {
      if (pkg && typeof pkg.status === "string" && counts[pkg.status] !== undefined) {
        counts[pkg.status] += 1;
      }
    });

    var parts = [plural(packages.length, "package")];
    STATUS_ORDER.forEach(function (status) {
      if (counts[status] > 0) {
        parts.push(counts[status] + " " + STATUS_SUMMARY_LABEL[status]);
      }
    });

    var line = h("p", "summary-line", parts.join(" · "));
    dom.summary.appendChild(line);

    var totalMs = telemetry ? num(telemetry.total_ms) : null;
    if (totalMs !== null) {
      dom.summary.appendChild(h("span", "summary-time", "total " + formatMs(totalMs)));
    }

    return parts.join(", ");
  }

  function buildVersionLine(pkg) {
    var current = str(pkg.current_version) || "unknown";
    var target = pkg.target_version === null || pkg.target_version === undefined
      ? ""
      : str(pkg.target_version);

    var version = h("p", "pkg-version");
    version.appendChild(h("span", "version-current", current));

    var arrow = h("span", "version-arrow", "→");
    arrow.setAttribute("aria-hidden", "true");
    version.appendChild(arrow);

    if (target) {
      version.appendChild(h("span", "version-target", target));
    } else {
      version.appendChild(h("span", "version-none", "no fixed version known"));
    }

    version.setAttribute(
      "aria-label",
      "Current version " + current +
        (target ? ", target version " + target : ", no fixed target version known")
    );
    return version;
  }

  function buildCveRow(cveIds) {
    if (!Array.isArray(cveIds)) {
      return null;
    }
    var ids = cveIds.filter(function (id) {
      return typeof id === "string" && id.length > 0;
    });
    if (!ids.length) {
      return null;
    }

    var row = h("div", "cve-row");
    row.appendChild(h("span", "meta-label", "CVEs"));
    var list = h("ul", "chip-list");
    ids.forEach(function (id) {
      list.appendChild(h("li", "chip", id));
    });
    row.appendChild(list);
    return row;
  }

  function severityMeta(severity) {
    if (typeof severity === "string" && SEVERITY_META[severity]) {
      return SEVERITY_META[severity];
    }
    var label = typeof severity === "string" && severity
      ? severity.replace(/_/g, " ")
      : "Change";
    return { label: label.charAt(0).toUpperCase() + label.slice(1), badge: "badge-neutral" };
  }

  function buildBreakingChange(change) {
    var item = h("li", "bc-item");
    var head = h("div", "bc-item-head");

    var sev = severityMeta(change && change.severity);
    head.appendChild(h("span", "badge " + sev.badge, sev.label));

    var releaseVersion = change ? str(change.release_version) : "";
    if (releaseVersion) {
      head.appendChild(h("span", "release-tag", releaseVersion));
    }
    item.appendChild(head);

    var summary = change ? str(change.summary) : "";
    if (summary) {
      item.appendChild(h("p", "bc-summary", summary));
    }

    var meta = h("div", "bc-meta");
    var chunkId = change ? str(change.chunk_id) : "";
    if (chunkId) {
      meta.appendChild(h("span", "bc-chunk", "chunk " + chunkId));
    }

    var sourceUrl = change ? str(change.source_url) : "";
    if (sourceUrl) {
      var safeUrl = safeHttpUrl(sourceUrl);
      if (safeUrl) {
        var link = h("a", "bc-source", sourceUrl);
        link.href = safeUrl;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        meta.appendChild(link);
      } else {
        meta.appendChild(h("span", "bc-source-plain", sourceUrl));
      }
    }

    if (meta.firstChild) {
      item.appendChild(meta);
    }
    return item;
  }

  function buildBreakingBlock(changes) {
    var block = h("div", "bc-block");
    block.appendChild(h("h4", "bc-heading", "Cited changes"));
    var list = h("ul", "bc-list");
    changes.forEach(function (change) {
      list.appendChild(buildBreakingChange(change));
    });
    block.appendChild(list);
    return block;
  }

  function renderPackage(pkg) {
    var status = pkg && typeof pkg.status === "string" ? pkg.status : "";
    var meta = STATUS_META[status] || {
      label: status || "Unknown status",
      tone: "neutral",
      badge: "badge-neutral"
    };

    var article = h("article", "pkg-card tone-" + meta.tone);

    var head = h("div", "pkg-head");
    head.appendChild(h("h3", "pkg-name", str(pkg.package) || "unknown-package"));
    head.appendChild(h("span", "badge " + meta.badge, meta.label));
    article.appendChild(head);

    article.appendChild(buildVersionLine(pkg));

    var cveRow = buildCveRow(pkg.cve_ids);
    if (cveRow) {
      article.appendChild(cveRow);
    }

    var changes = Array.isArray(pkg.breaking_changes) ? pkg.breaking_changes : [];
    var statusMessage = "";

    if (status === "UPGRADE_REQUIRED" && !changes.length) {
      statusMessage = STATUS_MESSAGE.UPGRADE_REQUIRED.text;
    } else if (status === "SAFE") {
      statusMessage = STATUS_MESSAGE.SAFE.text;
    } else if (status === "ABSTAINED_NO_EVIDENCE") {
      statusMessage = STATUS_MESSAGE.ABSTAINED_NO_EVIDENCE.text;
    } else if (status === "UNINDEXED_CHANGELOG") {
      statusMessage = STATUS_MESSAGE.UNINDEXED_CHANGELOG.text;
    }

    if (statusMessage) {
      var tone = STATUS_MESSAGE[status] ? STATUS_MESSAGE[status].tone : "";
      article.appendChild(h("p", "pkg-message" + (tone ? " " + tone : ""), statusMessage));
    }

    if (changes.length) {
      article.appendChild(buildBreakingBlock(changes));
    }

    return article;
  }

  function telemetryItem(label, value) {
    var item = h("div", "telemetry-item");
    item.appendChild(h("dt", "", label));
    item.appendChild(h("dd", "", value));
    return item;
  }

  function renderTelemetry(telemetry) {
    clear(dom.telemetryBody);
    dom.telemetry.open = false;

    if (!telemetry || typeof telemetry !== "object") {
      dom.telemetry.hidden = true;
      dom.telemetrySub.textContent = "";
      return;
    }

    var requestId = str(telemetry.request_id) || "—";
    var totalMs = num(telemetry.total_ms);

    dom.telemetry.hidden = false;
    dom.telemetrySub.textContent = "request " + requestId + " · " + formatMs(totalMs);

    var grid = h("dl", "telemetry-grid");
    grid.appendChild(telemetryItem("Request ID", requestId));
    grid.appendChild(telemetryItem("OSV lookup", formatMs(telemetry.osv_ms)));
    grid.appendChild(telemetryItem("Retrieval", formatMs(telemetry.retrieval_ms)));
    grid.appendChild(telemetryItem("Rerank", formatMs(telemetry.rerank_ms)));
    grid.appendChild(telemetryItem("LLM synthesis", formatMs(telemetry.llm_ms)));
    grid.appendChild(telemetryItem("Total", formatMs(telemetry.total_ms)));
    grid.appendChild(telemetryItem("Cache hits", num(telemetry.cache_hits) === null ? "—" : String(telemetry.cache_hits)));
    grid.appendChild(telemetryItem("Estimated cost", formatCost(telemetry.estimated_cost_usd)));
    dom.telemetryBody.appendChild(grid);

    var stages = [
      { key: "osv", label: "OSV", value: num(telemetry.osv_ms) },
      { key: "retrieval", label: "Retrieval", value: num(telemetry.retrieval_ms) },
      { key: "rerank", label: "Rerank", value: num(telemetry.rerank_ms) },
      { key: "llm", label: "LLM", value: num(telemetry.llm_ms) }
    ];

    var sum = 0;
    stages.forEach(function (stage) {
      sum += stage.value === null ? 0 : Math.max(0, stage.value);
    });

    var total = totalMs !== null && totalMs > 0 ? totalMs : sum;
    if (!(total > 0)) {
      return;
    }

    var other = Math.max(0, total - sum);
    var segments = [];
    stages.forEach(function (stage) {
      if (stage.value !== null && stage.value > 0) {
        segments.push({ label: stage.label, value: stage.value, key: stage.key });
      }
    });
    if (other > 0.05) {
      segments.push({ label: "Other", value: other, key: "other" });
    }

    var wrap = h("div", "stage-bar-wrap");
    var labelRow = h("div", "stage-bar-label");
    labelRow.appendChild(h("span", "", "Stage latency"));
    labelRow.appendChild(h("span", "", formatMs(total) + " total"));
    wrap.appendChild(labelRow);

    var bar = h("div", "stage-bar");
    bar.setAttribute("role", "img");
    var ariaParts = segments.map(function (segment) {
      return segment.label + " " + formatMs(segment.value);
    });
    bar.setAttribute("aria-label", "Stage latency: " + (ariaParts.join(", ") || "no data"));

    segments.forEach(function (segment) {
      var widthClass = pctClass(segment.value, total);
      if (!widthClass) {
        return;
      }
      bar.appendChild(h("span", "stage-seg seg-" + segment.key + " " + widthClass));
    });
    wrap.appendChild(bar);

    var legend = h("ul", "stage-legend");
    segments.forEach(function (segment) {
      var item = h("li", "");
      item.appendChild(h("span", "stage-dot dot-" + segment.key));
      item.appendChild(document.createTextNode(segment.label + " " + formatMs(segment.value)));
      legend.appendChild(item);
    });
    wrap.appendChild(legend);

    dom.telemetryBody.appendChild(wrap);
  }

  function showError(error) {
    var message = error && error.message
      ? error.message
      : "Something went wrong while analyzing the manifest.";

    dom.errorMessage.textContent = message;
    dom.errorBanner.hidden = false;

    if (error && error.requestId) {
      dom.errorMeta.textContent = "Request ID: " + error.requestId;
      dom.errorMeta.hidden = false;
    } else if (error && error.status) {
      dom.errorMeta.textContent = "HTTP " + error.status;
      dom.errorMeta.hidden = false;
    } else {
      dom.errorMeta.textContent = "";
      dom.errorMeta.hidden = true;
    }
  }

  function hideError() {
    dom.errorBanner.hidden = true;
    dom.errorMessage.textContent = "";
    dom.errorMeta.textContent = "";
    dom.errorMeta.hidden = true;
  }

  function renderReport(report) {
    if (!report || typeof report !== "object" || !Array.isArray(report.packages)) {
      throw makeError("The API response was missing the expected package list.", "", 200);
    }

    var packages = report.packages;
    var telemetry = report.telemetry && typeof report.telemetry === "object" ? report.telemetry : null;

    hideError();
    dom.resultsLoading.hidden = true;
    dom.resultsContent.hidden = false;

    var summaryText = renderSummary(packages, telemetry);

    clear(dom.resultsList);
    packages.forEach(function (pkg) {
      if (pkg && typeof pkg === "object") {
        dom.resultsList.appendChild(renderPackage(pkg));
      }
    });

    if (!packages.length) {
      showEmptyHint("No pinned dependencies", NO_PINS_TEXT);
    } else {
      dom.resultsEmpty.hidden = true;
      dom.resultsEmpty.querySelector(".empty-title").textContent = "No analysis yet";
      dom.resultsEmptyText.textContent = DEFAULT_EMPTY_TEXT;
    }

    renderTelemetry(telemetry);

    dom.resultsStatus.textContent =
      "Analysis complete. " + summaryText +
      (telemetry && num(telemetry.total_ms) !== null ? ", total " + formatMs(telemetry.total_ms) : "") + ".";
  }

  function showEmptyHint(title, message) {
    dom.resultsEmpty.querySelector(".empty-title").textContent = title;
    dom.resultsEmptyText.textContent = message;
    dom.resultsEmpty.hidden = false;
  }

  /* ---------- analyze ---------- */

  async function analyze() {
    if (state.loading) {
      return;
    }

    var content = dom.content.value;
    if (!content.trim()) {
      setEditorMessage("Add a manifest before analyzing.", "error");
      dom.content.focus();
      return;
    }

    var bytes = contentByteLength(content);
    if (bytes > MAX_CONTENT_BYTES) {
      setEditorMessage(
        "This manifest is " + formatBytes(bytes) + ". The limit is 256 KB (262,144 bytes) — trim it and try again.",
        "error"
      );
      return;
    }

    setEditorMessage("");
    hideError();
    dom.resultsEmpty.hidden = true;
    dom.resultsContent.hidden = true;
    dom.resultsLoading.hidden = false;
    dom.resultsStatus.textContent = "Analyzing manifest…";
    setLoading(true);

    var filename = dom.filename.value.trim() || DEFAULT_FILENAME;

    try {
      var report = await requestJSON("/v1/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json"
        },
        body: JSON.stringify({ filename: filename, content: content })
      });
      renderReport(report);
    } catch (error) {
      dom.resultsLoading.hidden = true;
      dom.resultsContent.hidden = true;
      showEmptyHint("No analysis yet", DEFAULT_EMPTY_TEXT);
      showError(error);
      dom.resultsStatus.textContent = "Analysis failed. " + (error && error.message ? error.message : "");
    } finally {
      setLoading(false);
    }
  }

  /* ---------- wiring ---------- */

  dom.content.addEventListener("input", function () {
    setEditorMessage("");
    clearActiveSample();
    updateAnalyzeState();
  });

  dom.filename.addEventListener("input", function () {
    clearActiveSample();
  });

  dom.form.addEventListener("submit", function (event) {
    event.preventDefault();
    analyze();
  });

  dom.form.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      analyze();
    }
  });

  dom.fileInput.addEventListener("change", function () {
    var files = dom.fileInput.files;
    var file = files && files.length ? files[0] : null;
    handleFile(file);
    /* Allow re-selecting the same file later. */
    dom.fileInput.value = "";
  });

  updateAnalyzeState();
  loadSamples();
})();
