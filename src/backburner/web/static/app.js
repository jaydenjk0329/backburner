(() => {
  const state = {
    source: "flights",
    dashboard: null,
    imported: null,
    loading: false,
  };

  const els = {
    backlog: document.getElementById("backlog"),
    status: document.getElementById("status"),
    stageTitle: document.getElementById("stage-title"),
    stageMeta: document.getElementById("stage-meta"),
    flightCount: document.getElementById("flight-count"),
    pageCount: document.getElementById("page-count"),
    dataNote: document.getElementById("data-note"),
    shipBody: document.getElementById("ship-body"),
    killBody: document.getElementById("kill-body"),
    attentionBars: document.getElementById("attention-bars"),
    evalFoot: document.getElementById("eval-foot"),
    run: document.getElementById("run-triage"),
    drop: document.getElementById("dropzone"),
    csv: document.getElementById("csv-input"),
  };

  function showStatus(message, isError = false) {
    els.status.hidden = !message;
    els.status.textContent = message || "";
    els.status.classList.toggle("is-error", Boolean(isError));
  }

  function money(value) {
    if (value == null || Number.isNaN(value)) return "—";
    return `$${Number(value).toFixed(0)}`;
  }

  function pct(value) {
    if (value == null || Number.isNaN(value)) return "—";
    return `${Math.round(Number(value) * 100)}%`;
  }

  function hostFromUrl(url) {
    try {
      return new URL(url).hostname.replace(/^www\./, "");
    } catch {
      return url || "page";
    }
  }

  function node(tag, className, text = "") {
    const el = document.createElement(tag);
    el.className = className;
    el.textContent = text;
    return el;
  }

  function setFinding(body, positive, title, description) {
    const card = body.closest(".gate");
    card.classList.toggle("ship", positive);
    card.classList.toggle("kill", !positive);
    card.querySelector(".gate-kicker").textContent = title;
    body.textContent = description;
  }

  function renderGates({ gates, triage, eval: report }) {
    const attention = triage.attention_top20;
    const gap = report.ranking_difference;
    const saving = report.saving_interval;
    const ranking = gates.ranking === "KEEP";
    const booking = gates.policy === "KEEP";
    const pp = value => (100 * value).toFixed(2);
    const usd = value => (value < 0 ? "−$" : "$") + Math.abs(value).toFixed(2);
    setFinding(
      els.shipBody, ranking, ranking ? "Exploratory ranking" : "Prefer departure date",
      `Ranking by estimated rise probability changes the share captured by ${pp(gap.estimate)} percentage points versus earliest departure (95% interval ${pp(gap.low)} to ${pp(gap.high)}). ` +
      (gap.low <= 0 ? "An advantage is uncertain." : "The interval is above zero.")
    );
    setFinding(
      els.killBody, booking, booking ? "Positive test savings" : "No clear savings",
      `The threshold rule saved ${usd(saving.estimate)} per search on average versus booking immediately (95% interval ${usd(saving.low)} to ${usd(saving.high)}). These are historical results.`
    );
    els.attentionBars.replaceChildren();
    for (const [label, value, cls] of [
      ["Rise prob.", attention.rise_probability, "fill"],
      ["Soonest", attention.soonest_departure, "fill muted"],
      ["Random", attention.random_expected, "fill warn"],
    ]) {
      const bar = node("div", "bar-row");
      const track = node("div", "track");
      const fill = node("div", cls);
      fill.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`;
      track.append(fill);
      bar.append(node("span", "", label), track, node("span", "", `${(100 * value).toFixed(1)}%`));
      els.attentionBars.append(bar);
    }
    els.evalFoot.textContent = `September 2022 · ${triage.n_test.toLocaleString()} test searches · ROC AUC ${report.roc_auc.toFixed(3)}. Figures cover the public test set only.`;
  }

  function renderBacklog() {
    if (!state.dashboard) return;
    const { triage, pages } = state.dashboard;
    const inFlights = state.source === "flights";
    const imported = state.imported;
    const flights = imported || triage;
    const rows = inFlights ? flights.rows.slice(0, 25) : pages.rows.slice(0, 25);
    els.flightCount.textContent = (imported?.n_rows ?? triage.n_test).toLocaleString();
    els.pageCount.textContent = pages.n_pages.toLocaleString();
    els.drop.hidden = !inFlights;
    els.run.textContent = imported ? "Restore examples" : "Reload examples";
    document.querySelectorAll(".source").forEach(btn => {
      const chosen = btn.dataset.source === state.source;
      btn.classList.toggle("is-active", chosen);
      btn.setAttribute("aria-pressed", String(chosen));
    });
    if (inFlights) {
      els.stageTitle.textContent = imported ? "Your searches" : "Flight searches";
      const sort = imported && !imported.scored_with_model
        ? "Earliest departure first" : "Estimated probability of a higher fare seven days later";
      els.stageMeta.textContent = `First ${rows.length} · ${sort}`;
    } else {
      els.stageTitle.textContent = "Saved pages";
      els.stageMeta.textContent = `First ${rows.length} · ${pct(pages.type_accuracy)} type accuracy on ${pages.n_pages} test pages. The example policy prioritizes ${pages.time_sensitive_types.join(", ")}.`;
    }
    const list = document.createDocumentFragment();
    rows.forEach((row, i) => {
      // Keep imported values and page titles as text, including special characters.
      const item = node("li", "");
      const detail = node("div", "");
      const meta = node("div", "item-meta");
      if (inFlights) {
        const dates = row.flight_date ? ` · ${row.search_date} → ${row.flight_date}` : "";
        detail.append(
          node("p", "item-title", row.route.replace("->", " → ")),
          node("p", "item-sub", `${row.days_to_departure} days out${dates}`)
        );
        meta.append(node("span", "fare", money(row.min_fare)));
        if (row.p_rise != null) meta.append(node("span", "prob", `Rise ${pct(row.p_rise)}`));
      } else {
        detail.append(
          node("p", "item-title", hostFromUrl(row.url)),
          node("p", "item-sub", `Predicted ${row.predicted_type} · Labeled ${row.category}`)
        );
        meta.append(
          node("span", row.time_sensitive ? "badge now" : "badge wait",
               row.time_sensitive ? "Soon" : "Later"),
          node("span", "prob", `Type ${pct(row.p_predicted_type)}`)
        );
      }
      item.append(node("span", "idx", String(i + 1).padStart(2, "0")), detail, meta);
      list.append(item);
    });
    els.backlog.replaceChildren(list);
  }

  async function loadDashboard() {
    state.loading = true;
    els.run.disabled = true;
    els.csv.disabled = true;
    showStatus("Preparing historical searches and page predictions…");
    try {
      const res = await fetch("/api/dashboard");
      if (!res.ok) throw new Error(await res.text());
      state.dashboard = await res.json();
      state.imported = null;
      els.dataNote.textContent = "Public test data · historical fares and website categories. Rankings are for review only.";
      renderGates(state.dashboard);
      renderBacklog();
      showStatus("");
    } catch (err) {
      showStatus(`Failed to load dashboard: ${err.message || err}`, true);
    } finally {
      state.loading = false;
      els.run.disabled = false;
      els.csv.disabled = false;
    }
  }

  async function importCsv(file) {
    if (state.loading || !state.dashboard) return;
    if (file.size > 2 * 1024 * 1024) {
      showStatus("Choose a CSV up to 2 MB.", true);
      return;
    }
    state.loading = true;
    els.run.disabled = true;
    els.csv.disabled = true;
    showStatus(`Importing ${file.name}…`);
    try {
      const res = await fetch("/api/import/flights", {
        method: "POST",
        headers: { "Content-Type": "text/csv; charset=utf-8" },
        body: file,
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || res.statusText);
      state.imported = payload;
      state.source = "flights";
      renderBacklog();
      showStatus(
        payload.note
          ? `Imported ${payload.n_rows} rows. ${payload.note}`
          : `Imported and model-scored ${payload.n_rows} rows.`
      );
    } catch (err) {
      showStatus(`Import failed: ${err.message || err}`, true);
    } finally {
      state.loading = false;
      els.run.disabled = false;
      els.csv.disabled = false;
      els.csv.value = "";
    }
  }

  document.querySelectorAll(".source").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.source = btn.dataset.source;
      showStatus("");
      renderBacklog();
    });
  });

  els.run.addEventListener("click", () => {
    if (!state.loading) loadDashboard();
  });

  ["dragenter", "dragover"].forEach((name) => {
    els.drop.addEventListener(name, (event) => {
      event.preventDefault();
      els.drop.classList.add("is-hot");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    els.drop.addEventListener(name, (event) => {
      event.preventDefault();
      els.drop.classList.remove("is-hot");
    });
  });
  els.drop.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) importCsv(file);
  });
  els.csv.addEventListener("change", () => {
    const file = els.csv.files?.[0];
    if (file) importCsv(file);
  });

  loadDashboard();
})();
