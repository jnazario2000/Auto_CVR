/* AutoCode Verifier Studio — Interactive Frontend Controller */

const state = {
  templates: [],
  selectedTemplateId: "web_app_flask",
  tasks: [],
  runs: [],
  tests: {},          // { "tests/test_app.py": "..." }
  activeTestPath: "",
  pendingProposal: null,
  activeRunId: null,
  activeRun: null,
  eventSource: null,
  health: null,
};

const CONDITION_HELP = {
  structured_report: {
    cls: "",
    html:
      "<strong>Full Verification Pipeline:</strong> Runs syntax, Ruff/mypy, pytest+coverage, and Bandit + builds the AST/coverage Knowledge Graph + sends a structured report to the <strong>Refinement Agent</strong>. Stops when all 4 stages pass.",
  },
  baseline_raw: {
    cls: "baseline-mode",
    html:
      "<strong>Without Verification Pipeline (Raw Baseline):</strong> The coding agent sees <strong>ONLY raw syntax/pytest pass/fail output</strong> (no verification report, no knowledge graph, no Ruff/mypy/Bandit feedback, no Refinement Agent). Stops as soon as functional tests pass; post-hoc static/security checks still run silently for apples-to-apples quality comparison.",
  },
  structured_no_graph: {
    cls: "",
    html:
      "<strong>No-Graph Ablation:</strong> Runs the 4-stage verification pipeline and Refinement Agent, with Knowledge Graph fault localization disabled.",
  },
};

function updateConditionInfo() {
  const sel = $("runConditionSelect");
  const box = $("conditionInfoBox");
  if (!sel || !box) return;
  const info = CONDITION_HELP[sel.value] || CONDITION_HELP.structured_report;
  box.className = `condition-info ${info.cls}`.trim();
  box.innerHTML = info.html;
}

const $ = (id) => document.getElementById(id);

function showToast(msg, durationMs = 3500) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), durationMs);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function switchTab(tabName) {
  document.querySelectorAll(".step-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
  $("testsActiveTaskLabel").textContent = $("taskId").value.trim() || "(unsaved)";
  if (tabName === "run") {
    refreshTasksList().then(() => {
      const curr = $("taskId").value.trim();
      if (curr && Array.from($("runTaskSelect").options).some((o) => o.value === curr)) {
        $("runTaskSelect").value = curr;
      }
    });
    refreshRunsList();
  }
}

/* --------------------------------------------------------------------------
 * System Health & Initial Boot
 * -------------------------------------------------------------------------- */
async function loadHealth() {
  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    state.health = data;

    const dEl = $("healthDocker");
    dEl.textContent = data.docker_sandbox_ok ? "Docker Sandbox: Ready" : "Docker Sandbox: Unavailable";
    dEl.className = `pill ${data.docker_sandbox_ok ? "pill-ok" : "pill-fail"}`;

    const oEl = $("healthOllama");
    const codeProvider = data.defaults?.code_agent?.provider || "ollama";
    const codeModel = data.defaults?.code_agent?.model || "";
    if (codeProvider === "ollama") {
      oEl.textContent = data.ollama_ok
        ? `Ollama: Ready (${data.ollama_models.length} model${data.ollama_models.length === 1 ? "" : "s"})`
        : "Ollama: Offline";
      oEl.className = `pill ${data.ollama_ok ? "pill-ok" : "pill-warn"}`;
    } else if (codeProvider === "google") {
      oEl.textContent = data.gemini_key_set
        ? `Gemini: Ready (${codeModel})`
        : `Gemini: API Key Not Set`;
      oEl.className = `pill ${data.gemini_key_set ? "pill-ok" : "pill-fail"}`;
    } else {
      oEl.textContent = `LLM: ${codeProvider} (${codeModel})`;
      oEl.className = "pill pill-ok";
    }

    const gEl = $("healthGithub");
    gEl.textContent = data.github_token_set ? "GitHub Push: Ready" : "GitHub Token: Not Set";
    gEl.className = `pill ${data.github_token_set ? "pill-ok" : "pill-warn"}`;

    if (data.defaults) {
      $("enhancerProvider").value = data.defaults.spec_enhancer.provider || "ollama";
      $("enhancerModel").value = data.defaults.spec_enhancer.model || "qwen2.5-coder:3b";
      $("runBudget").value = data.defaults.iteration_budget || 7;
      $("runSeed").value = data.defaults.seed ?? 42;
      $("chkPauseBetween").checked = !!data.defaults.pause_between_iterations;
      const savedPush = localStorage.getItem("autocvr.push_to_github");
      $("chkPushGithub").checked =
        savedPush !== null ? savedPush === "true" : !!data.defaults.push_to_github;
      $("chkIgnoreStaticWarnings").checked = data.defaults.ignore_static_warnings !== false;
    }
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

async function loadTemplates() {
  const resp = await fetch("/api/software-templates");
  const data = await resp.json();
  state.templates = data.templates || [];

  const grid = $("templateGrid");
  grid.innerHTML = "";
  for (const tpl of state.templates) {
    const card = document.createElement("div");
    card.className = `template-card ${tpl.id === state.selectedTemplateId ? "selected" : ""}`;
    card.dataset.tplId = tpl.id;
    card.innerHTML = `<h4>${escapeHtml(tpl.title)}</h4><p>${escapeHtml(tpl.tagline)}</p>`;
    card.addEventListener("click", () => applyTemplate(tpl.id));
    grid.appendChild(card);
  }
  applyTemplate(state.selectedTemplateId, true);
}

function applyTemplate(templateId, silent = false) {
  const tpl = state.templates.find((t) => t.id === templateId);
  if (!tpl) return;
  state.selectedTemplateId = templateId;
  document.querySelectorAll(".template-card").forEach((c) => {
    c.classList.toggle("selected", c.dataset.tplId === templateId);
  });

  $("taskLanguage").value = tpl.language || "python";
  $("taskFramework").value = tpl.framework || "";
  $("taskEntrypoint").value = tpl.entrypoint || "app.py";
  $("taskDependencies").value = tpl.dependencies || "";
  $("taskCriteria").value = tpl.satisfaction_criteria || "";
  $("taskHarnessInstructions").value = tpl.harness_instructions || "";

  if (!$("taskRequirements").value.trim() || silent) {
    $("taskRequirements").value = tpl.starter_requirements || "";
  }
  if (Object.keys(state.tests).length === 0 && tpl.starter_test_name) {
    state.tests = { [tpl.starter_test_name]: tpl.starter_test_code || "" };
    state.activeTestPath = tpl.starter_test_name;
    renderTestEditor();
  }
  updateTaskTxtPreview();
  if (!silent) showToast(`Applied "${tpl.title}" preset`);
}

/* --------------------------------------------------------------------------
 * Task Loading, Previewing, and Saving
 * -------------------------------------------------------------------------- */
async function refreshTasksList() {
  const resp = await fetch("/api/tasks");
  const data = await resp.json();
  state.tasks = data.tasks || [];

  const loadSel = $("existingTaskSelect");
  const runSel = $("runTaskSelect");
  const prevRun = runSel.value;

  loadSel.innerHTML = `<option value="">-- New Task --</option>`;
  runSel.innerHTML = "";

  for (const t of state.tasks) {
    const label = `${t.task_id} — ${t.name} (${t.test_count} test files)`;
    loadSel.insertAdjacentHTML("beforeend", `<option value="${escapeHtml(t.task_id)}">${escapeHtml(label)}</option>`);
    runSel.insertAdjacentHTML("beforeend", `<option value="${escapeHtml(t.task_id)}">${escapeHtml(label)}</option>`);
  }
  if (prevRun && state.tasks.some((t) => t.task_id === prevRun)) {
    runSel.value = prevRun;
  }
}

async function loadExistingTask(taskId) {
  if (!taskId) return;
  const resp = await fetch(`/api/tasks/${encodeURIComponent(taskId)}`);
  if (!resp.ok) {
    showToast("Failed to load task");
    return;
  }
  const t = await resp.json();
  $("taskId").value = t.task_id;
  $("taskName").value = t.name;
  $("taskLanguage").value = t.language || "python";
  $("taskFramework").value = t.framework || "";
  $("taskEntrypoint").value = t.entrypoint || "app.py";
  $("taskDependencies").value = t.dependencies || "";
  $("taskCriteria").value = t.satisfaction_criteria || "";
  $("taskHarnessInstructions").value = t.harness_instructions || "";
  $("taskRequirements").value = t.requirements || "";
  $("taskInterfaceContract").value = t.interface_contract || "";
  $("taskTxtPreview").textContent = t.raw_text || "";

  state.tests = t.tests || {};
  const keys = Object.keys(state.tests).sort();
  state.activeTestPath = keys[0] || "";
  renderTestEditor();
  $("testsActiveTaskLabel").textContent = t.task_id;
  showToast(`Loaded task "${t.task_id}" with ${keys.length} test file(s)`);
}

function buildTaskPayload() {
  saveCurrentEditorIntoState();
  return {
    task_id: $("taskId").value.trim(),
    name: $("taskName").value.trim() || $("taskId").value.trim(),
    software_type: state.selectedTemplateId,
    language: $("taskLanguage").value.trim() || "python",
    framework: $("taskFramework").value.trim(),
    entrypoint: $("taskEntrypoint").value.trim() || "app.py",
    dependencies: $("taskDependencies").value.trim(),
    satisfaction_criteria: $("taskCriteria").value.trim(),
    harness_instructions: $("taskHarnessInstructions").value.trim(),
    requirements: $("taskRequirements").value.trim(),
    interface_contract: $("taskInterfaceContract").value.trim(),
    tests: state.tests,
  };
}

function updateTaskTxtPreview() {
  const p = buildTaskPayload();
  const testNames = Object.keys(p.tests).sort();
  const preview = [
    "=== TASK_METADATA ===",
    `task_id: ${p.task_id}`,
    `name: ${p.name}`,
    `software_type: ${p.software_type}`,
    `language: ${p.language}`,
    `framework: ${p.framework}`,
    `entrypoint: ${p.entrypoint}`,
    `dependencies: ${p.dependencies}`,
    `satisfaction_criteria: ${p.satisfaction_criteria}`,
    "",
    "=== HARNESS_INSTRUCTIONS ===",
    p.harness_instructions,
    "",
    "=== REQUIREMENTS ===",
    p.requirements,
    "",
    "=== INTERFACE_CONTRACT ===",
    p.interface_contract || "(optional)",
    "",
    "=== TEST_MANIFEST ===",
    "functional_tests:",
    ...testNames.map((n) => `  - ${n}`),
  ].join("\n");
  $("taskTxtPreview").textContent = preview;
}

async function saveTaskToBackend() {
  const payload = buildTaskPayload();
  if (!payload.task_id) {
    showToast("Please enter a Task Folder ID first.");
    return false;
  }
  const resp = await fetch("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    showToast(data.error || "Could not save task");
    return false;
  }
  $("taskTxtPreview").textContent = data.task_txt || "";
  await refreshTasksList();
  showToast(`Saved tasks/${data.task_id}/${data.task_id}.txt (${data.all_tests.length} tests)`);
  return true;
}

/* --------------------------------------------------------------------------
 * Step 2: Test File Editor & Upload
 * -------------------------------------------------------------------------- */
function saveCurrentEditorIntoState() {
  const path = $("activeTestPath").value.trim();
  const content = $("activeTestContent").value;
  if (state.activeTestPath && state.activeTestPath !== path && state.tests[state.activeTestPath] !== undefined) {
    delete state.tests[state.activeTestPath];
  }
  if (path) {
    const normalized = path.startsWith("tests/") ? path : `tests/${path}`;
    state.tests[normalized] = content;
    state.activeTestPath = normalized;
  }
}

function renderTestEditor() {
  const listEl = $("testFileList");
  const keys = Object.keys(state.tests).sort();
  if (keys.length === 0) {
    listEl.innerHTML = `<div class="empty-state">No test files yet. Add a test file, upload <code>.py</code> files, or use the 3rd LLM Enhancer.</div>`;
    $("activeTestPath").value = "";
    $("activeTestContent").value = "";
    return;
  }
  if (!state.activeTestPath || state.tests[state.activeTestPath] === undefined) {
    state.activeTestPath = keys[0];
  }
  listEl.innerHTML = "";
  for (const key of keys) {
    const item = document.createElement("div");
    item.className = `test-file-item ${key === state.activeTestPath ? "active" : ""}`;
    item.textContent = key;
    item.addEventListener("click", () => {
      saveCurrentEditorIntoState();
      state.activeTestPath = key;
      renderTestEditor();
    });
    listEl.appendChild(item);
  }
  $("activeTestPath").value = state.activeTestPath;
  $("activeTestContent").value = state.tests[state.activeTestPath] || "";
}

function addStarterTestFile() {
  saveCurrentEditorIntoState();
  const idx = Object.keys(state.tests).length + 1;
  const tpl = state.templates.find((t) => t.id === state.selectedTemplateId);
  const name = `tests/test_feature_${idx}.py`;
  state.tests[name] =
    (tpl && tpl.starter_test_code) ||
    "def test_example():\n    assert True\n";
  state.activeTestPath = name;
  renderTestEditor();
  showToast(`Created ${name}`);
}

async function handleTestFileUpload(fileList) {
  if (!fileList || fileList.length === 0) return;
  saveCurrentEditorIntoState();
  for (const file of fileList) {
    const content = await file.text();
    const rel = file.name.startsWith("tests/") ? file.name : `tests/${file.name}`;
    state.tests[rel] = content;
    state.activeTestPath = rel;
  }
  renderTestEditor();
  showToast(`Added ${fileList.length} uploaded test file(s) — remember to save!`);
}

/* --------------------------------------------------------------------------
 * Step 2: 3rd Unrelated LLM Spec & Test Enhancer
 * -------------------------------------------------------------------------- */
async function runSpecEnhancer() {
  const payload = buildTaskPayload();
  payload.provider = $("enhancerProvider").value;
  payload.model = $("enhancerModel").value.trim();
  payload.enhance_requirements = $("chkEnhanceReqs").checked;
  payload.enhance_tests = $("chkEnhanceTests").checked;

  if (!payload.enhance_requirements && !payload.enhance_tests) {
    showToast("Check at least one enhancement option.");
    return;
  }

  const btn = $("btnRunEnhancer");
  const statusEl = $("enhancerStatus");
  btn.disabled = true;
  statusEl.textContent = `Calling 3rd LLM (${payload.provider}: ${payload.model || "default"}) to flesh out requirements & tests...`;
  statusEl.classList.remove("hidden");
  $("enhancerProposal").classList.add("hidden");

  try {
    const resp = await fetch("/api/enhance-spec", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      statusEl.textContent = data.error || "Enhancement failed.";
      return;
    }

    state.pendingProposal = data;
    statusEl.classList.add("hidden");
    $("enhancerMeta").textContent =
      `Model: ${data.provider}/${data.model} • ${data.tokens_used} tokens • ${data.latency_sec}s`;

    const notesEl = $("enhancerNotesList");
    notesEl.innerHTML = "";
    const notes = data.improvement_notes && data.improvement_notes.length
      ? data.improvement_notes
      : ["Specification and tests reviewed by 3rd LLM."];
    for (const n of notes) {
      notesEl.insertAdjacentHTML("beforeend", `<li>${escapeHtml(n)}</li>`);
    }

    $("enhancerReqPreview").textContent =
      `--- REQUIREMENTS ---\n${data.enhanced_requirements}\n\n--- INTERFACE CONTRACT ---\n${data.enhanced_interface_contract}`;

    const genTests = data.generated_tests || {};
    const testKeys = Object.keys(genTests);
    $("enhancerTestCount").textContent = String(testKeys.length);
    $("enhancerTestsPreview").textContent = testKeys.length
      ? testKeys.map((k) => `# === ${k} ===\n${genTests[k]}`).join("\n\n")
      : "(No new test files generated)";

    $("enhancerProposal").classList.remove("hidden");
    showToast("3rd LLM proposal ready! Review and click Accept to apply.");
  } catch (err) {
    statusEl.textContent = `Network error calling 3rd LLM: ${err}`;
  } finally {
    btn.disabled = false;
  }
}

function acceptEnhancerProposal() {
  const p = state.pendingProposal;
  if (!p) return;
  if ($("chkEnhanceReqs").checked) {
    $("taskRequirements").value = p.enhanced_requirements || $("taskRequirements").value;
    $("taskInterfaceContract").value = p.enhanced_interface_contract || $("taskInterfaceContract").value;
    if (p.suggested_dependencies) $("taskDependencies").value = p.suggested_dependencies;
    if (p.suggested_satisfaction_criteria) $("taskCriteria").value = p.suggested_satisfaction_criteria;
  }
  if ($("chkEnhanceTests").checked && p.generated_tests) {
    for (const [k, v] of Object.entries(p.generated_tests)) {
      state.tests[k] = v;
      state.activeTestPath = k;
    }
    renderTestEditor();
  }
  updateTaskTxtPreview();
  $("enhancerProposal").classList.add("hidden");
  state.pendingProposal = null;
  showToast("Applied 3rd LLM enhancements! Click Save Task & Tests to write to disk.");
}

/* --------------------------------------------------------------------------
 * Step 3: Live Runs, Pause/Continue/Auto-Continue, & GitHub Links
 * -------------------------------------------------------------------------- */
function formatRunOptionLabel(r) {
  const shortCond =
    r.condition === "baseline_raw"
      ? "Without Pipeline"
      : r.condition === "structured_no_graph"
      ? "No Graph"
      : "With Pipeline";
  const folderTag = r.folder_name && r.folder_name !== r.run_id ? `[${r.folder_name}] ` : "";
  const testsStr = r.tests_total ? `${r.tests_passed}/${r.tests_total} tests` : `${r.iterations_completed} iters`;
  const findingsStr = r.final_findings_count != null ? `, ${r.final_findings_count} findings` : "";
  return `${folderTag}${r.task_id} • ${shortCond} • ${testsStr}${findingsStr} (s${r.seed})`;
}

function populateCompareSelectors(runs) {
  const selA = $("compareRunA");
  const selB = $("compareRunB");
  if (!selA || !selB) return;
  const completed = (runs || []).filter(
    (r) => !r.live || r.status === "completed" || r.status === "stopped"
  );
  const prevA = selA.value;
  const prevB = selB.value;

  const optsHtml = completed.length
    ? completed
        .map(
          (r) =>
            `<option value="${escapeHtml(r.run_id)}">${escapeHtml(formatRunOptionLabel(r))}</option>`
        )
        .join("")
    : `<option value="">-- No completed runs yet --</option>`;
  selA.innerHTML = optsHtml;
  selB.innerHTML = optsHtml;

  if (prevA && completed.some((r) => r.run_id === prevA)) {
    selA.value = prevA;
  } else {
    const firstWith = completed.find((r) => r.condition === "structured_report");
    if (firstWith) selA.value = firstWith.run_id;
  }

  if (prevB && completed.some((r) => r.run_id === prevB)) {
    selB.value = prevB;
  } else {
    const firstWithout = completed.find((r) => r.condition === "baseline_raw");
    if (firstWithout) {
      selB.value = firstWithout.run_id;
    } else if (completed.length > 1) {
      selB.value = completed[1].run_id;
    }
  }
}

async function compareSelectedRuns() {
  const runA = $("compareRunA")?.value;
  const runB = $("compareRunB")?.value;
  const out = $("compareResult");
  if (!out) return;
  if (!runA || !runB) {
    out.innerHTML = `<div class="empty-state">Complete at least two runs to compare them side by side.</div>`;
    return;
  }
  out.innerHTML = `<div class="status-inline">Computing standardized comparison metrics...</div>`;
  try {
    const resp = await fetch(
      `/api/runs/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`
    );
    const data = await resp.json();
    if (!resp.ok) {
      out.innerHTML = `<div class="error-box">${escapeHtml(data.error || "Comparison failed")}</div>`;
      return;
    }
    renderComparisonResult(data);
  } catch (err) {
    out.innerHTML = `<div class="error-box">Comparison failed: ${escapeHtml(String(err))}</div>`;
  }
}

function renderComparisonResult(data) {
  const out = $("compareResult");
  const a = data.run_a;
  const b = data.run_b;
  const d = data.deltas;

  const fmtDelta = (val, { higherBetter = true, suffix = "", pct = false, decimals = 0 } = {}) => {
    if (val === null || val === undefined || Number.isNaN(val)) {
      return `<span class="delta-neutral">N/A</span>`;
    }
    const scaled = pct ? val * 100 : val;
    const rounded = Number(scaled.toFixed(decimals));
    const sign = rounded > 0 ? "+" : "";
    const txt = `${sign}${rounded.toFixed(decimals)}${pct ? "%" : suffix}`;
    if (rounded === 0) return `<span class="delta-neutral">${txt}</span>`;
    const isGood = higherBetter ? rounded > 0 : rounded < 0;
    return `<span class="${isGood ? "delta-good" : "delta-bad"}">${txt}</span>`;
  };

  const passBadge = (ok) =>
    `<span class="pill ${ok ? "pill-ok" : "pill-fail"}">${ok ? "PASS" : "FAIL"}</span>`;

  const fmtTraj = (traj) =>
    (traj || [])
      .map(
        (t) =>
          `Iter ${t.iteration}: ${t.tests_passed}/${t.tests_total} tests, ${t.findings_count} findings`
      )
      .join(" &rarr; ");

  const labelA = a.folder_name && a.folder_name !== a.run_id ? `${a.folder_name}` : a.run_id;
  const labelB = b.folder_name && b.folder_name !== b.run_id ? `${b.folder_name}` : b.run_id;

  const ghLink = (r) =>
    r.github_branch_url
      ? `<a href="${escapeHtml(r.github_branch_url)}" target="_blank" rel="noopener" style="color:#93c5fd">Open GitHub Branch &#8599;</a>`
      : `<span class="delta-neutral">Local only</span>`;

  out.innerHTML = `
    <div class="compare-summary-banner">
      Comparing <strong>Run A</strong> (<code>${escapeHtml(labelA)}</code> — ${escapeHtml(a.condition_display)})
      vs. <strong>Run B</strong> (<code>${escapeHtml(labelB)}</code> — ${escapeHtml(b.condition_display)}).
      Delta column shows <strong>Run A &minus; Run B</strong> (green = Run A better).
    </div>
    <table class="compare-table">
      <thead>
        <tr>
          <th>Metric</th>
          <th>Run A: ${escapeHtml(a.condition_display)}</th>
          <th>Run B: ${escapeHtml(b.condition_display)}</th>
          <th>Delta (A &minus; B)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Functional Tests Passed</strong></td>
          <td><strong>${a.tests_passed}/${a.tests_total}</strong> (${(a.test_pass_rate * 100).toFixed(1)}%) ${passBadge(a.functional_succeeded)}</td>
          <td><strong>${b.tests_passed}/${b.tests_total}</strong> (${(b.test_pass_rate * 100).toFixed(1)}%) ${passBadge(b.functional_succeeded)}</td>
          <td>${fmtDelta(d.test_pass_rate, { higherBetter: true, pct: true, decimals: 1 })} (${fmtDelta(d.tests_passed, { higherBetter: true })} tests)</td>
        </tr>
        <tr>
          <td><strong>Full 4-Stage Verification</strong><br><small style="color:var(--muted)">Syntax + Ruff/mypy + Tests + Bandit</small></td>
          <td>${passBadge(a.succeeded)}</td>
          <td>${passBadge(b.succeeded)}</td>
          <td>${fmtDelta(d.succeeded, { higherBetter: true })}</td>
        </tr>
        <tr>
          <td><strong>Remaining Findings (Post-Hoc)</strong></td>
          <td><strong>${a.remaining_findings}</strong> total (syntax: ${a.remaining_syntax_findings}, static: ${a.remaining_static_findings}, security: ${a.remaining_security_findings})</td>
          <td><strong>${b.remaining_findings}</strong> total (syntax: ${b.remaining_syntax_findings}, static: ${b.remaining_static_findings}, security: ${b.remaining_security_findings})</td>
          <td>${fmtDelta(d.remaining_findings, { higherBetter: false })} total<br><small>static ${fmtDelta(d.remaining_static_findings, { higherBetter: false })}, sec ${fmtDelta(d.remaining_security_findings, { higherBetter: false })}</small></td>
        </tr>
        <tr>
          <td><strong>Line Coverage</strong></td>
          <td>${a.final_coverage_percent != null ? a.final_coverage_percent.toFixed(2) + "%" : "N/A"}</td>
          <td>${b.final_coverage_percent != null ? b.final_coverage_percent.toFixed(2) + "%" : "N/A"}</td>
          <td>${fmtDelta(d.final_coverage_percent, { higherBetter: true, suffix: "%", decimals: 2 })}</td>
        </tr>
        <tr>
          <td><strong>Final Progress Score</strong></td>
          <td>${Number(a.final_progress_score).toFixed(3)}</td>
          <td>${Number(b.final_progress_score).toFixed(3)}</td>
          <td>${fmtDelta(d.final_progress_score, { higherBetter: true, decimals: 3 })}</td>
        </tr>
        <tr>
          <td><strong>Iterations &amp; Convergence</strong></td>
          <td>${a.iterations_completed} total (func: ${a.iterations_to_functional_convergence ?? "—"}, full: ${a.iterations_to_convergence ?? "—"})</td>
          <td>${b.iterations_completed} total (func: ${b.iterations_to_functional_convergence ?? "—"}, full: ${b.iterations_to_convergence ?? "—"})</td>
          <td>${fmtDelta(d.iterations_completed, { higherBetter: false })} iters</td>
        </tr>
        <tr>
          <td><strong>Regressions</strong></td>
          <td>${a.regression_count} (${(a.regression_rate * 100).toFixed(1)}% of transitions)</td>
          <td>${b.regression_count} (${(b.regression_rate * 100).toFixed(1)}% of transitions)</td>
          <td>${fmtDelta(d.regression_count, { higherBetter: false })}</td>
        </tr>
        <tr>
          <td><strong>Stop Reason</strong></td>
          <td><code>${escapeHtml(a.stop_reason)}</code></td>
          <td><code>${escapeHtml(b.stop_reason)}</code></td>
          <td><span class="delta-neutral">—</span></td>
        </tr>
        <tr>
          <td><strong>LLM Tokens &amp; Duration</strong></td>
          <td>${Number(a.total_tokens).toLocaleString()} tok (code: ${Number(a.code_agent_tokens).toLocaleString()}, refine: ${Number(a.refinement_agent_tokens).toLocaleString()}) • ${Number(a.run_duration_sec).toFixed(1)}s</td>
          <td>${Number(b.total_tokens).toLocaleString()} tok (code: ${Number(b.code_agent_tokens).toLocaleString()}, refine: ${Number(b.refinement_agent_tokens).toLocaleString()}) • ${Number(b.run_duration_sec).toFixed(1)}s</td>
          <td>${fmtDelta(d.total_tokens, { higherBetter: false })} tok<br><small>${fmtDelta(d.run_duration_sec, { higherBetter: false, suffix: "s", decimals: 1 })}</small></td>
        </tr>
        <tr>
          <td><strong>Iteration Trajectory</strong></td>
          <td><small>${fmtTraj(a.trajectory)}</small></td>
          <td><small>${fmtTraj(b.trajectory)}</small></td>
          <td><span class="delta-neutral">—</span></td>
        </tr>
        <tr>
          <td><strong>GitHub Snapshot</strong></td>
          <td>${ghLink(a)}</td>
          <td>${ghLink(b)}</td>
          <td><span class="delta-neutral">—</span></td>
        </tr>
      </tbody>
    </table>
  `;
}

async function refreshRunsList() {
  const resp = await fetch("/api/runs");
  const data = await resp.json();
  const listEl = $("recentRunsList");
  const runs = data.runs || [];
  state.runs = runs;
  populateCompareSelectors(runs);
  if (!runs.length) {
    listEl.innerHTML = `<div class="empty-state">No runs yet.</div>`;
    return;
  }
  listEl.innerHTML = "";
  for (const r of runs) {
    const div = document.createElement("div");
    div.className = `run-list-item ${r.run_id === state.activeRunId ? "active" : ""}`;
    const pillClass =
      r.status === "waiting_for_user"
        ? "pill-warn"
        : r.status === "running"
        ? "pill-info"
        : r.status === "failed"
        ? "pill-fail"
        : "pill-ok";
    const condBadge =
      r.condition === "baseline_raw"
        ? `<span class="pill pill-warn" style="font-size:0.7rem;padding:2px 7px">NO PIPELINE</span>`
        : `<span class="pill pill-info" style="font-size:0.7rem;padding:2px 7px">WITH PIPELINE</span>`;
    const tokenBadge =
      r.token_limit_failures > 0 ||
      r.error_kind === "quota_exhausted" ||
      r.error_kind === "context_length_exceeded"
        ? `<span class="pill pill-fail" style="font-size:0.7rem;padding:2px 7px">TOKEN LIMIT</span>`
        : "";
    const folderLine =
      r.folder_name && r.folder_name !== r.run_id
        ? `<div style="color:#93c5fd;font-size:0.75rem">📁 ${escapeHtml(r.folder_name)}</div>`
        : "";
    const scoreStr = r.tests_total ? ` • ${r.tests_passed}/${r.tests_total} tests` : "";
    div.innerHTML = `
      <div class="row-top">
        <strong>${escapeHtml(r.task_id)}</strong>
        <span class="pill ${pillClass}">${escapeHtml(r.status)}</span>
      </div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:2px 0">
        ${condBadge}
        ${tokenBadge}
        <span>iters=${r.iterations_completed}${scoreStr} • seed=${r.seed}</span>
      </div>
      ${folderLine}
      <div style="color:var(--muted);font-size:0.73rem">${escapeHtml(r.run_id)}</div>
    `;
    div.addEventListener("click", () => attachToRun(r.run_id));
    listEl.appendChild(div);
  }
}

async function startNewRun() {
  const taskId = $("runTaskSelect").value;
  if (!taskId) {
    showToast("Select a task first.");
    return;
  }
  $("btnStartRun").disabled = true;
  try {
    const resp = await fetch("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_id: taskId,
        condition: $("runConditionSelect").value,
        budget: Number($("runBudget").value) || 7,
        seed: Number($("runSeed").value) || 42,
        pause_between_iterations: $("chkPauseBetween").checked,
        push_to_github: $("chkPushGithub").checked,
        ignore_static_warnings: $("chkIgnoreStaticWarnings").checked,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showToast(data.error || "Failed to start run");
      return;
    }
    showToast(`Started run ${data.run.run_id}`);
    await refreshRunsList();
    attachToRun(data.run.run_id);
  } finally {
    $("btnStartRun").disabled = false;
  }
}

function attachToRun(runId) {
  if (state.eventSource) {
    state.eventSource.close();
    state.eventSource = null;
  }
  state.activeRunId = runId;
  $("runEmptyState").classList.add("hidden");
  $("activeRunView").classList.remove("hidden");

  // Stream live SSE events
  const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/stream`);
  state.eventSource = es;

  es.onmessage = (msg) => {
    try {
      const payload = JSON.parse(msg.data);
      if (payload.run) {
        state.activeRun = payload.run;
        renderActiveRun(payload.run);
      }
      if (payload.event && payload.event.type === "run_completed") {
        refreshRunsList();
      }
    } catch (e) {
      console.error("SSE parse error:", e);
    }
  };
  es.onerror = () => {
    // Gracefully fetch latest snapshot once stream closes
    fetch(`/api/runs/${encodeURIComponent(runId)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d && d.run) {
          state.activeRun = d.run;
          renderActiveRun(d.run);
        }
      });
    es.close();
  };
}

function renderGithubLinksHtml(iter) {
  const links = iter.github_links || {};
  const treeUrl = links.tree_url || iter.github_tree_url || "";
  const commitUrl = links.commit_url || iter.github_commit_url || "";
  const reportUrl = links.report_url || iter.github_report_url || "";
  const branchUrl = links.branch_url || "";

  if (treeUrl) {
    return `
      <a class="btn btn-sm btn-github" href="${escapeHtml(treeUrl)}" target="_blank" rel="noopener">
        Open Iteration ${iter.iteration} Code on GitHub &#8599;
      </a>
      ${commitUrl ? `<a class="btn btn-sm btn-secondary" href="${escapeHtml(commitUrl)}" target="_blank" rel="noopener">Commit Diff &#8599;</a>` : ""}
      ${reportUrl ? `<a class="btn btn-sm btn-secondary" href="${escapeHtml(reportUrl)}" target="_blank" rel="noopener">Report on GitHub &#8599;</a>` : ""}
      ${branchUrl ? `<a class="btn btn-sm btn-secondary" href="${escapeHtml(branchUrl)}" target="_blank" rel="noopener">Branch &#8599;</a>` : ""}
    `;
  }
  const msg = iter.push_message || "Local commit only (GitHub upload off).";
  return `<span class="pill pill-muted">${escapeHtml(msg)}</span>`;
}

function renderActiveRun(run) {
  const pill = $("runStatusPill");
  const isPlateauPause = run.status === "waiting_for_user" && run.pause_reason === "progress_plateau";
  const statusMap = {
    starting: ["STARTING", "pill-info"],
    running: ["RUNNING", "pill-info"],
    stopping: ["STOPPING...", "pill-warn"],
    waiting_for_user: [isPlateauPause ? "PLATEAU — CONTINUE?" : "PAUSED FOR REVIEW", "pill-warn"],
    completed: ["COMPLETED", "pill-ok"],
    stopped: ["STOPPED BY USER", "pill-warn"],
    failed: ["FAILED", "pill-fail"],
  };
  const [label, cls] = statusMap[run.status] || [run.status.toUpperCase(), "pill-muted"];
  pill.textContent = label;
  pill.className = `pill ${cls}`;

  const isBaseline = run.condition === "baseline_raw";
  const modePill = $("runModePill");
  if (modePill) {
    if (isBaseline) {
      modePill.textContent = "WITHOUT PIPELINE (RAW TESTS ONLY)";
      modePill.className = "pill pill-warn";
    } else if (run.condition === "structured_no_graph") {
      modePill.textContent = "WITH PIPELINE (NO GRAPH)";
      modePill.className = "pill pill-info";
    } else {
      modePill.textContent = "WITH VERIFICATION PIPELINE";
      modePill.className = "pill pill-info";
    }
  }

  const anyIterPushed = (run.iterations || []).some(
    (it) => it.pushed_to_github || (it.github_links && it.github_links.tree_url)
  );
  const uploadEnabled = !!run.push_to_github;

  $("runHeaderTitle").textContent = `${run.task_id} — ${run.condition} (Iteration ${run.current_iteration}/${run.budget})`;
  $("runMetaLine").innerHTML =
    `Run ID: <code>${escapeHtml(run.run_id)}</code>` +
    (run.git_branch ? ` • Branch: <code>${escapeHtml(run.git_branch)}</code>` : "") +
    (run.github_repo_url && (uploadEnabled || anyIterPushed)
      ? ` • <a href="${escapeHtml(run.github_repo_url)}" target="_blank" rel="noopener" style="color:#93c5fd">GitHub Repo &#8599;</a>`
      : ` • <span style="color:var(--muted)">Local Git only (GitHub upload off)</span>`);

  $("livePauseToggle").checked = !!run.pause_between_iterations;
  const isStopping = run.status === "stopping";
  const isLive =
    run.status === "running" ||
    run.status === "waiting_for_user" ||
    run.status === "starting" ||
    isStopping;
  $("livePauseToggle").disabled = !isLive || isStopping;
  if ($("livePushGithubToggle")) {
    $("livePushGithubToggle").checked = uploadEnabled;
    $("livePushGithubToggle").disabled = !isLive || isStopping;
  }
  $("btnStopRun").classList.toggle("hidden", !isLive);
  $("btnStopRun").disabled = isStopping;
  $("btnStopRun").textContent = isStopping ? "Stopping..." : "Stop Run";

  // Highlight current phase pill & adapt step labels for baseline_raw & GitHub upload toggle
  const gitStepLabel = uploadEnabled ? "4. GitHub Push" : "4. Local Git Save";
  const phaseLabels = isBaseline
    ? {
        generating_code: "1. Code Agent",
        verifying: "2. Pytest (+Post-Hoc Eval)",
        building_graph: "3. Knowledge Graph (Off)",
        committing_git: gitStepLabel,
        refining_prompt: "5. Raw Test Feedback",
      }
    : {
        generating_code: "1. Code Agent",
        verifying: "2. Docker Verifier",
        building_graph:
          run.condition === "structured_no_graph"
            ? "3. Knowledge Graph (Off)"
            : "3. Knowledge Graph",
        committing_git: gitStepLabel,
        refining_prompt: "5. Refine / Review",
      };
  document.querySelectorAll("#phaseTrack .phase-step").forEach((el) => {
    const p = el.dataset.phase;
    if (phaseLabels[p]) el.textContent = phaseLabels[p];
    const skipped =
      p === "building_graph" && (isBaseline || run.condition === "structured_no_graph");
    el.classList.toggle("skipped", skipped);
    const active =
      !skipped &&
      (p === run.current_phase ||
        (p === "generating_code" && run.current_phase === "writing_files") ||
        (p === "committing_git" && run.current_phase === "generating_report") ||
        (p === "refining_prompt" && run.current_phase === "paused_for_review"));
    el.classList.toggle("active", active);
  });
  $("phaseMessage").textContent = run.phase_message || "";

  // Dedicated Token Limit / Quota Exhausted Alert Banner
  const tokenAlertBox = $("tokenAlertBox");
  if (tokenAlertBox) {
    const isFatalToken =
      run.error_kind === "quota_exhausted" || run.error_kind === "context_length_exceeded";
    const truncatedIters = (run.iterations || []).filter((it) => it.token_limit_hit);
    if (isFatalToken) {
      const title = run.error_title || "Model Ran Out of Tokens";
      const advice =
        run.error_advice ||
        "Check your API quota/rate limit in .env or switch models / adjust max_tokens in config.yaml.";
      tokenAlertBox.className = "token-alert fatal";
      tokenAlertBox.innerHTML = `
        <h4>&#9888; ${escapeHtml(title)}</h4>
        <p>${escapeHtml(advice)}</p>
      `;
    } else if (truncatedIters.length > 0) {
      const itemsHtml = truncatedIters
        .flatMap((it) =>
          (it.token_limit_warnings && it.token_limit_warnings.length
            ? it.token_limit_warnings
            : [`Iteration ${it.iteration} hit the model's output token limit and was truncated.`]
          ).map((w) => `<li><strong>Iteration ${it.iteration}:</strong> ${escapeHtml(w)}</li>`)
        )
        .join("");
      tokenAlertBox.className = "token-alert";
      tokenAlertBox.innerHTML = `
        <h4>&#9888; Token Limit Warning (${truncatedIters.length} iteration${truncatedIters.length === 1 ? "" : "s"} truncated)</h4>
        <ul>${itemsHtml}</ul>
      `;
    } else {
      tokenAlertBox.className = "token-alert hidden";
      tokenAlertBox.innerHTML = "";
    }
  }

  if (run.error) {
    $("runErrorBox").textContent = run.error;
    $("runErrorBox").classList.remove("hidden");
  } else {
    $("runErrorBox").classList.add("hidden");
  }

  // Pause-for-review / Plateau-override banner
  const pauseBanner = $("pauseBanner");
  if (run.status === "waiting_for_user") {
    const latestIter = run.iterations[run.iterations.length - 1];
    if (isPlateauPause) {
      $("pauseBannerTitle").textContent = "Progress Plateau Detected — Continue Anyway?";
      $("btnContinueOne").textContent = "Continue Anyway (Next Iteration \u2192)";
      $("btnContinueAuto").textContent = "Continue Automatically (Ignore Plateau)";
      $("btnPauseStop").textContent = "Stop Here (Accept Plateau)";
    } else {
      $("pauseBannerTitle").textContent = "Paused Before Next Iteration — Review Newest Version";
      $("btnContinueOne").textContent = "Continue to Next Iteration \u2192";
      $("btnContinueAuto").textContent = "Continue Automatically (No More Pauses)";
      $("btnPauseStop").textContent = "Stop Here";
    }
    $("pauseBannerMsg").textContent = run.phase_message;
    $("pauseGithubLinks").innerHTML = latestIter ? renderGithubLinksHtml(latestIter) : "";
    pauseBanner.classList.remove("hidden");
  } else {
    pauseBanner.classList.add("hidden");
  }

  // Render iteration cards (newest first so latest GitHub link is immediately visible)
  const container = $("iterationsContainer");
  container.innerHTML = "";
  const iters = [...(run.iterations || [])].reverse();
  iters.forEach((iter, idx) => {
    const card = document.createElement("div");
    card.className = `iter-card ${idx === 0 ? "latest" : ""}`;

    const badge = iter.overall_passed
      ? `<span class="pill pill-ok">ALL STAGES PASSED</span>`
      : iter.functional_passed
      ? `<span class="pill pill-warn">FUNCTIONAL PASSED (STATIC/SECURITY ISSUES)</span>`
      : `<span class="pill pill-fail">NEEDS REPAIR</span>`;

    const regBadge = iter.has_regressions
      ? `<span class="pill pill-fail">REGRESSION DETECTED</span>`
      : "";

    const tokenLimitBadge = iter.token_limit_hit
      ? `<span class="pill pill-warn">TOKEN LIMIT HIT</span>`
      : "";

    const tokenWarnList = iter.token_limit_warnings || [];
    const tokenWarningHtml =
      iter.token_limit_hit || tokenWarnList.length
        ? `<div class="iter-token-warning">
            <strong>&#9888; Model ran out of output tokens on this iteration</strong>
            <ul>${(tokenWarnList.length
              ? tokenWarnList
              : ["Model output was truncated before finishing all files. Increase `max_tokens` in `config.yaml` or switch to a larger-output model."]
            )
              .map((w) => `<li>${escapeHtml(w)}</li>`)
              .join("")}</ul>
          </div>`
        : "";

    const tokMetricHtml =
      iter.code_prompt_tokens || iter.code_completion_tokens
        ? `<span>Tokens: <strong>${Number(iter.code_prompt_tokens || 0).toLocaleString()} in / ${Number(iter.code_completion_tokens || 0).toLocaleString()} out</strong>${
            iter.code_finish_reason && !["stop", "end_turn"].includes(String(iter.code_finish_reason).toLowerCase())
              ? ` (${escapeHtml(iter.code_finish_reason)})`
              : ""
          }</span>`
        : "";

    const stagePill = (name, ok) =>
      `<span class="pill ${ok ? "pill-ok" : "pill-fail"}">${name}: ${ok ? "PASS" : "FAIL"}</span>`;

    const suspects = iter.suspect_regions || [];
    const suspectsHtml = suspects.length
      ? `<details class="advanced-box"><summary>Top Localized Fault Regions (${suspects.length})</summary><ul>${suspects
          .map(
            (s) =>
              `<li><code>${escapeHtml(s.file)}:${escapeHtml(s.symbol)}</code> (score=${s.score}, hop=${s.hop_distance}) — ${escapeHtml((s.reasons || [])[0] || "")}</li>`
          )
          .join("")}</ul></details>`
      : "";

    const fbText = iter.feedback_sent || "";
    const fbIsRaw = isBaseline || iter.feedback_mode === "raw_test_output";
    const fbLabel = fbIsRaw
      ? `View Exact Feedback Sent to Code Agent for Iteration ${iter.iteration + 1} (Raw Pytest Output Only — No Report / No Refinement)`
      : `View Exact Feedback Sent to Code Agent for Iteration ${iter.iteration + 1} (Refinement Agent Repair Prompt)`;
    const feedbackHtml = fbText
      ? `<details class="advanced-box feedback-audit-box ${fbIsRaw ? "raw-only" : ""}">
          <summary>${fbLabel}</summary>
          <pre class="code-preview">${escapeHtml(fbText)}</pre>
        </details>`
      : "";

    const reportSummaryLabel = isBaseline
      ? `View Post-Hoc Evaluation Report (Iteration ${String(iter.iteration).padStart(2, "0")} — Measured for Comparison Only, NOT Shown to Code Agent)`
      : `View Full Verification Report (Iteration ${String(iter.iteration).padStart(2, "0")})`;

    card.innerHTML = `
      <div class="iter-header">
        <h4>Iteration ${String(iter.iteration).padStart(2, "0")} ${idx === 0 ? "(Newest)" : ""}</h4>
        <div class="btn-group">${badge} ${tokenLimitBadge} ${regBadge}</div>
      </div>
      ${tokenWarningHtml}
      <div class="stage-pills">
        ${stagePill("Syntax", iter.syntax_passed)}
        ${stagePill(isBaseline ? "Static (Post-Hoc)" : "Static (Ruff/mypy)", iter.static_passed)}
        ${stagePill(`Tests (${iter.tests_passed}/${iter.tests_total})`, iter.tests_stage_passed)}
        ${stagePill(isBaseline ? "Security (Post-Hoc)" : "Security (Bandit)", iter.security_passed)}
      </div>
      <div class="metrics-strip">
        <span>Tests: <strong>${iter.tests_passed}/${iter.tests_total}</strong></span>
        <span>Coverage: <strong>${iter.coverage_percent != null ? iter.coverage_percent + "%" : "N/A"}</strong></span>
        <span>Findings: <strong>${iter.findings_count}</strong> (static: ${iter.static_findings_count ?? 0}, sec: ${iter.security_findings_count ?? 0})</span>
        <span>Progress: <strong>${Number(iter.progress_score || 0).toFixed(3)}</strong></span>
        <span>Files: <strong>${(iter.files_written || []).length}</strong></span>
        ${tokMetricHtml}
      </div>
      <div class="github-link-row">
        ${renderGithubLinksHtml(iter)}
      </div>
      ${suspectsHtml}
      ${feedbackHtml}
      <details class="advanced-box">
        <summary>${reportSummaryLabel}</summary>
        <pre class="code-preview">${escapeHtml(iter.report_markdown || "(Report not loaded)")}</pre>
      </details>
    `;
    container.appendChild(card);
  });
}

async function sendRunAction(endpoint, body = {}) {
  if (!state.activeRunId) return;
  const actionButtons = [
    $("btnContinueOne"),
    $("btnContinueAuto"),
    $("btnPauseStop"),
    $("btnStopRun"),
  ].filter(Boolean);
  if (endpoint === "continue" || endpoint === "stop") {
    actionButtons.forEach((b) => { b.disabled = true; });
    $("pauseBanner").classList.add("hidden");
    if (endpoint === "continue") {
      $("phaseMessage").textContent = "Resuming next iteration...";
    } else if (endpoint === "stop") {
      $("runStatusPill").textContent = "STOPPING...";
      $("runStatusPill").className = "pill pill-warn";
      $("btnStopRun").textContent = "Stopping...";
      $("phaseMessage").textContent = "Stopping run — aborting active LLM/verification step...";
    }
  }
  try {
    const resp = await fetch(`/api/runs/${encodeURIComponent(state.activeRunId)}/${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok) {
      showToast(data.error || `Action ${endpoint} failed`);
      if (state.activeRun) renderActiveRun(state.activeRun);
      return;
    }
    if (data.run) {
      state.activeRun = data.run;
      renderActiveRun(data.run);
    }
  } catch (err) {
    showToast(`Action ${endpoint} failed: ${err}`);
    if (state.activeRun) renderActiveRun(state.activeRun);
  } finally {
    if (!state.activeRun || state.activeRun.status !== "stopping") {
      actionButtons.forEach((b) => { b.disabled = false; });
    }
  }
}

async function openWorkspaceFilesModal() {
  if (!state.activeRunId) return;
  const resp = await fetch(`/api/runs/${encodeURIComponent(state.activeRunId)}/files`);
  const data = await resp.json();
  const files = data.files || {};
  const keys = Object.keys(files).sort();

  const listEl = $("modalFileList");
  const codeEl = $("modalFileContent");
  listEl.innerHTML = "";
  if (!keys.length) {
    listEl.innerHTML = `<div class="empty-state">No generated files written yet.</div>`;
    codeEl.textContent = "";
  } else {
    keys.forEach((k, idx) => {
      const el = document.createElement("div");
      el.className = `test-file-item ${idx === 0 ? "active" : ""}`;
      el.textContent = k;
      el.addEventListener("click", () => {
        listEl.querySelectorAll(".test-file-item").forEach((n) => n.classList.remove("active"));
        el.classList.add("active");
        codeEl.textContent = files[k];
      });
      listEl.appendChild(el);
    });
    codeEl.textContent = files[keys[0]];
  }
  $("filesModal").classList.remove("hidden");
}

/* --------------------------------------------------------------------------
 * Wire Event Listeners on Boot
 * -------------------------------------------------------------------------- */
document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".step-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("btnLoadTask").addEventListener("click", () => loadExistingTask($("existingTaskSelect").value));
  $("btnPreviewTaskTxt").addEventListener("click", updateTaskTxtPreview);
  $("btnSaveTaskOnly").addEventListener("click", saveTaskToBackend);
  $("btnToTests").addEventListener("click", async () => {
    if (await saveTaskToBackend()) switchTab("tests");
  });

  $("btnAddStarterTest").addEventListener("click", addStarterTestFile);
  $("testFileUploadInput").addEventListener("change", (e) => {
    handleTestFileUpload(e.target.files);
    e.target.value = "";
  });
  $("btnSaveActiveTest").addEventListener("click", () => {
    saveCurrentEditorIntoState();
    renderTestEditor();
    showToast(`Updated ${state.activeTestPath} in draft — click Save Task & Tests to write to disk`);
  });
  $("btnDeleteActiveTest").addEventListener("click", () => {
    if (!state.activeTestPath) return;
    delete state.tests[state.activeTestPath];
    state.activeTestPath = "";
    renderTestEditor();
  });

  $("btnRunEnhancer").addEventListener("click", runSpecEnhancer);
  $("btnAcceptProposal").addEventListener("click", acceptEnhancerProposal);
  $("btnDiscardProposal").addEventListener("click", () => {
    state.pendingProposal = null;
    $("enhancerProposal").classList.add("hidden");
  });

  $("btnBackToBuild").addEventListener("click", () => switchTab("build"));
  $("btnSaveTaskAndTests").addEventListener("click", saveTaskToBackend);
  $("btnToRun").addEventListener("click", async () => {
    if (await saveTaskToBackend()) switchTab("run");
  });

  $("runConditionSelect").addEventListener("change", updateConditionInfo);
  updateConditionInfo();

  $("btnToggleCompare").addEventListener("click", async () => {
    const card = $("compareRunsCard");
    const opening = card.classList.contains("hidden");
    card.classList.toggle("hidden", !opening);
    if (opening) {
      await refreshRunsList();
      if ($("compareRunA").value && $("compareRunB").value) {
        await compareSelectedRuns();
      }
    }
  });
  $("btnCloseCompare").addEventListener("click", () => $("compareRunsCard").classList.add("hidden"));
  $("btnRunCompare").addEventListener("click", compareSelectedRuns);

  $("btnStartRun").addEventListener("click", startNewRun);
  $("btnRefreshRuns").addEventListener("click", refreshRunsList);
  $("btnContinueOne").addEventListener("click", () => sendRunAction("continue", { auto_continue: false }));
  $("btnContinueAuto").addEventListener("click", () => {
    const fromPlateau = state.activeRun && state.activeRun.pause_reason === "progress_plateau";
    sendRunAction("continue", { auto_continue: true, ignore_plateau: fromPlateau });
    showToast(
      fromPlateau
        ? "Continuing automatically and ignoring further plateaus."
        : "Switched to Auto-Continue — remaining iterations will run without pausing."
    );
  });
  $("btnPauseStop").addEventListener("click", () => sendRunAction("stop"));
  $("btnStopRun").addEventListener("click", () => sendRunAction("stop"));
  $("chkPushGithub").addEventListener("change", (e) => {
    localStorage.setItem("autocvr.push_to_github", String(e.target.checked));
  });
  $("livePauseToggle").addEventListener("change", (e) => {
    sendRunAction("settings", { pause_between_iterations: e.target.checked });
    showToast(e.target.checked ? "Will pause after current iteration." : "Auto-continue enabled.");
  });
  if ($("livePushGithubToggle")) {
    $("livePushGithubToggle").addEventListener("change", (e) => {
      sendRunAction("settings", { push_to_github: e.target.checked });
      showToast(
        e.target.checked
          ? "Upcoming iterations will upload to GitHub."
          : "GitHub upload disabled — upcoming iterations will save locally only."
      );
    });
  }

  $("btnViewWorkspaceFiles").addEventListener("click", openWorkspaceFilesModal);
  $("btnCloseFilesModal").addEventListener("click", () => $("filesModal").classList.add("hidden"));
  $("filesModalBackdrop").addEventListener("click", () => $("filesModal").classList.add("hidden"));

  await Promise.all([loadHealth(), loadTemplates(), refreshTasksList(), refreshRunsList()]);
});
