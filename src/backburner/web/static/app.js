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

  function renderGates(dashboard) {
    const gates = dashboard.gates || {};
    const triage = dashboard.triage || {};
    const attention = triage.attention_top20 || {};
    const rankingKeep = gates.ranking === "KEEP" || gates.ranking_useful;
    const policyKill = gates.policy === "KILL" || !gates.policy_claims_savings;

    els.shipBody.textContent = rankingKeep
      ? `Rise-probability ranking captures ${(attention.rise_probability * 100).toFixed(1)}% of waiting cost in the top 20% vs ${(attention.soonest_departure * 100).toFixed(1)}% for soonest departure. Use the list to decide where to look first.`
      : (gates.ranking_reasons || ["Ranking did not clear the ship gate."]).join(" ");

    const saving = triage.mean_saving_vs_book_now;
    els.killBody.textContent = policyKill
      ? `Do not sell book/wait as dollar-saving advice on this window (mean ${saving >= 0 ? "+" : ""}$${Number(saving).toFixed(2)} / trip vs always book now). Show p(rise) as context only.`
      : `Policy clearing the savings gate at $${Number(saving).toFixed(2)} / trip.`;

    const bars = [
      ["Rise prob.", attention.rise_probability, "fill"],
      ["Soonest", attention.soonest_departure, "fill muted"],
      ["Random", attention.random_expected, "fill warn"],
    ];
    els.attentionBars.innerHTML = bars
      .map(([label, value, cls]) => {
        const width = Math.max(0, Math.min(1, Number(value) || 0)) * 100;
        return `<div class="bar-row"><span>${label}</span><div class="track"><div class="${cls}" style="width:${width}%"></div></div><span>${(width).toFixed(1)}%</span></div>`;
      })
      .join("");

    // trigger CSS transition after paint
    requestAnimationFrame(() => {
      els.attentionBars.querySelectorAll(".fill").forEach((el) => {
        const target = el.style.width;
        el.style.width = "0%";
        requestAnimationFrame(() => {
          el.style.width = target;
        });
      });
    });

    const verdict = gates.product_verdict || "—";
    els.evalFoot.textContent = `Verdict ${verdict} · ROC AUC ${Number(dashboard.eval?.roc_auc ?? 0).toFixed(3)} · n_test ${triage.n_test?.toLocaleString() || "—"}`;
  }

  function flightRows() {
    if (state.imported?.rows?.length) return state.imported.rows;
    return state.dashboard?.triage?.rows || [];
  }

  function pageRows() {
    return (state.dashboard?.pages?.rows || []).slice(0, 25);
  }

  function renderBacklog() {
    const flights = flightRows();
    const pages = pageRows();
    els.flightCount.textContent = String(
      state.dashboard?.triage?.n_test ?? flights.length
    );
    els.pageCount.textContent = String(
      state.dashboard?.pages?.n_pages ?? pages.length
    );

    if (state.source === "flights") {
      els.stageTitle.textContent = "Flight backlog";
      els.stageMeta.textContent = state.imported
        ? `Imported ${state.imported.n_rows} rows${state.imported.scored_with_model ? " · model scored" : " · soonest-departure fallback"}`
        : `Held-out test trips · ranked by p(fare rises)`;
      els.backlog.innerHTML = flights
        .map((row, i) => {
          const route = row.route || `${row.startingAirport}→${row.destinationAirport}`;
          const advice = row.advice === "book" ? "context: lean book" : row.advice === "wait" ? "context: lean wait" : row.advice;
          return `<li>
            <span class="idx">${String(i + 1).padStart(2, "0")}</span>
            <div>
              <p class="item-title">${route}</p>
              <p class="item-sub">${row.days_to_departure != null ? `${Math.round(row.days_to_departure)} days out` : "—"} · ${advice}</p>
            </div>
            <div class="item-meta">
              <span class="fare">${money(row.min_fare)}</span>
              <span class="prob"><span class="dot" aria-hidden="true"></span>Rise prob. ${pct(row.p_rise)}</span>
            </div>
          </li>`;
        })
        .join("") || `<li><span class="idx">—</span><div><p class="item-title">No flights yet</p></div></li>`;
      return;
    }

    els.stageTitle.textContent = "Saved pages";
    els.stageMeta.textContent = `Type → urgency policy · sensitive: ${(state.dashboard?.pages?.time_sensitive_types || []).join(", ")}`;
    els.backlog.innerHTML = pages
      .map((row, i) => {
        const now = row.advice === "act now";
        return `<li>
          <span class="idx">${String(i + 1).padStart(2, "0")}</span>
          <div>
            <p class="item-title">${hostFromUrl(row.url)}</p>
            <p class="item-sub">${row.predicted_type} · true ${row.category} · p=${pct(row.p_predicted_type)}</p>
            <span class="badge ${now ? "now" : "wait"}">${now ? "Act now" : "Can wait"}</span>
          </div>
          <div class="item-meta">
            <span class="fare">${now ? "Soon" : "Later"}</span>
          </div>
        </li>`;
      })
      .join("");
  }

  async function loadDashboard() {
    state.loading = true;
    els.run.disabled = true;
    showStatus("Fitting models on real processed data (first load can take a bit)…");
    try {
      const res = await fetch("/api/dashboard?top_n=25");
      if (!res.ok) throw new Error(await res.text());
      state.dashboard = await res.json();
      state.imported = null;
      els.dataNote.textContent =
        `Public processed data · train ≤ ${state.dashboard.max_train_rows?.toLocaleString()} · test ≤ ${state.dashboard.max_eval_rows?.toLocaleString()}`;
      renderGates(state.dashboard);
      renderBacklog();
      showStatus("");
    } catch (err) {
      showStatus(`Failed to load dashboard: ${err.message || err}`, true);
    } finally {
      state.loading = false;
      els.run.disabled = false;
    }
  }

  async function importCsv(file) {
    showStatus(`Importing ${file.name}…`);
    try {
      const text = await file.text();
      const res = await fetch("/api/import/flights", {
        method: "POST",
        headers: { "Content-Type": "text/csv; charset=utf-8" },
        body: text,
      });
      const payload = await res.json();
      if (!res.ok) throw new Error(payload.error || res.statusText);
      state.imported = payload;
      state.source = "flights";
      document.querySelectorAll(".source").forEach((btn) => {
        btn.classList.toggle("is-active", btn.dataset.source === "flights");
      });
      renderBacklog();
      showStatus(
        payload.note
          ? `Imported ${payload.n_rows} rows. ${payload.note}`
          : `Imported and model-scored ${payload.n_rows} rows.`
      );
    } catch (err) {
      showStatus(`Import failed: ${err.message || err}`, true);
    }
  }

  document.querySelectorAll(".source").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.source = btn.dataset.source;
      document.querySelectorAll(".source").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderBacklog();
    });
  });

  els.run.addEventListener("click", () => {
    if (!state.loading) loadDashboard();
  });

  window.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "r") {
      event.preventDefault();
      if (!state.loading) loadDashboard();
    }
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
