/* llmcoder local studio progressive enhancement: responsive navbar & post-interaction validation */
(() => {
  // 1. Responsive site navigation (wide inline vs narrow popover)
  const header = document.querySelector(".site-header");
  if (header) {
    const inner = header.querySelector(".header-inner");
    const menu = header.querySelector("#site-menu");
    let lastWidth = header.getBoundingClientRect().width;

    const updateNavLayout = () => {
      if (!inner || !menu) return;
      header.classList.add("is-measuring");
      const wasOpen = menu.matches(":popover-open, .\\:popover-open");
      if (wasOpen && typeof menu.hidePopover === "function") {
        try { menu.hidePopover(); } catch (_) {}
      }
      menu.removeAttribute("popover");
      header.classList.add("is-wide");
      const wide = inner.scrollWidth <= inner.clientWidth;
      if (!wide) {
        header.classList.remove("is-wide");
        menu.setAttribute("popover", "auto");
        if (wasOpen && typeof menu.showPopover === "function") {
          try { menu.showPopover(); } catch (_) {}
        }
      }
      requestAnimationFrame(() => header.classList.remove("is-measuring"));
    };

    if ("ResizeObserver" in window) {
      const ro = new ResizeObserver((entries) => {
        const w = entries[0]?.contentRect?.width ?? 0;
        const isWide = header.classList.contains("is-wide");
        if (isWide || w > lastWidth) {
          updateNavLayout();
        }
        lastWidth = w;
      });
      ro.observe(header);
      if (menu) ro.observe(menu);
    }
    updateNavLayout();
  }

  // 2. Post-interaction accessible form validation (sync aria-invalid & aria-describedby)
  const announcer = document.createElement("div");
  announcer.setAttribute("aria-live", "polite");
  announcer.classList.add("visually-hidden");
  document.body.append(announcer);

  let announceTimer;
  let announcedField;
  const flagged = new WeakSet();
  const announced = new WeakSet();
  const dirtyState = new WeakMap();
  const supportsUserInvalid = typeof CSS !== "undefined" && CSS.supports && CSS.supports("selector(:user-invalid)");

  const linkError = (el, shown) => {
    const errorId = el.dataset.error;
    if (!errorId) return;
    const ids = (el.getAttribute("aria-describedby") || "").split(/\s+/).filter((id) => id && id !== errorId);
    if (shown) ids.push(errorId);
    if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
    else el.removeAttribute("aria-describedby");
  };

  const announceError = (el) => {
    const errEl = document.getElementById(el.dataset.error || "");
    if (!errEl) return;
    const labelText = el.labels?.[0]?.textContent?.trim() ? `${el.labels[0].textContent.trim()}: ` : "";
    clearTimeout(announceTimer);
    announcer.textContent = "";
    announcedField = el;
    announceTimer = setTimeout(() => {
      announcer.textContent = labelText + errEl.textContent.replace(/\s+/g, " ").trim();
    }, 450);
  };

  const syncAria = (el, shouldAnnounce = false) => {
    if (!el || !el.matches || !el.matches("input, select, textarea")) return;
    const invalid = supportsUserInvalid
      ? el.matches(":user-invalid")
      : Boolean(dirtyState.get(el)?.hasBlurred && !el.validity.valid);

    if (!supportsUserInvalid && dirtyState.get(el)?.hasBlurred) {
      el.classList.toggle("user-invalid-fallback", !el.validity.valid);
    }

    if (invalid) {
      if (shouldAnnounce && !announced.has(el)) {
        announceError(el);
        announced.add(el);
      }
      el.setAttribute("aria-invalid", "true");
      linkError(el, true);
      flagged.add(el);
    } else if (flagged.has(el) || el.getAttribute("aria-invalid") !== "true") {
      el.setAttribute("aria-invalid", "false");
      linkError(el, false);
      flagged.delete(el);
      announced.delete(el);
      if (announcedField === el) {
        clearTimeout(announceTimer);
        announcer.textContent = "";
      }
    }
  };

  const initValidation = (root = document) => {
    root.querySelectorAll("input, select, textarea").forEach((el) => {
      if (!el.hasAttribute("aria-invalid")) el.setAttribute("aria-invalid", "false");
    });
  };
  initValidation();

  document.addEventListener("blur", (e) => {
    const el = e.target;
    if (!supportsUserInvalid && el?.checkValidity) {
      const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
      st.hasBlurred = true;
      dirtyState.set(el, st);
    }
    syncAria(el, true);
  }, true);

  document.addEventListener("input", (e) => {
    const el = e.target;
    if (!supportsUserInvalid && el?.checkValidity) {
      const st = dirtyState.get(el) || { hasInteracted: false, hasBlurred: false };
      st.hasInteracted = true;
      dirtyState.set(el, st);
    }
    if (el?.hasAttribute?.("aria-invalid")) syncAria(el, false);
  });

  document.addEventListener("change", (e) => syncAria(e.target, true), true);
  document.addEventListener("invalid", (e) => {
    const el = e.target;
    if (!supportsUserInvalid) dirtyState.set(el, { hasInteracted: true, hasBlurred: true });
    announced.add(el);
    syncAria(el, false);
  }, true);

  // htmx drops 4xx responses by default; on the run form the 400 body is the error message to show.
  document.addEventListener("htmx:beforeSwap", (e) => {
    if (e.detail.target?.id === "run-feedback" && e.detail.xhr.status === 400) {
      e.detail.shouldSwap = true;
      e.detail.isError = false;
    }
  });

  document.addEventListener("htmx:afterSwap", (e) => {
    initValidation(e.detail?.elt || document);
  });

  // 3. Dynamic codebook category row add helper
  let dynamicCatSeq = 1000;
  window.llmcoderAddExampleRow = () => {
    const list = document.getElementById("example-rows");
    const tpl = document.getElementById("example-row-template");
    if (!list || !tpl) return;
    list.appendChild(tpl.content.cloneNode(true));
    list.lastElementChild?.querySelector("input")?.focus();
  };

  window.llmcoderAddCatRow = () => {
    const list = document.getElementById("cat-rows");
    if (!list) return;
    const seq = dynamicCatSeq++;
    const row = document.createElement("div");
    row.className = "cat-row";
    row.innerHTML = `
      <div class="field">
        <label for="cat-name-${seq}">Name (snake_case)</label>
        <input id="cat-name-${seq}" type="text" name="cat_name" required pattern="[a-z][a-z0-9_]*" placeholder="new_category" aria-invalid="false">
      </div>
      <div class="field">
        <label for="cat-def-${seq}">Definition</label>
        <input id="cat-def-${seq}" type="text" name="cat_def" required placeholder="Clear rule for when this applies." aria-invalid="false">
      </div>
      <div class="field">
        <label for="cat-val-${seq}">Values</label>
        <input id="cat-val-${seq}" type="text" name="cat_values" value="0, 1" aria-invalid="false">
      </div>
      <button class="btn btn--secondary" type="button" onclick="this.closest('.cat-row').remove()">Remove category</button>
    `;
    list.appendChild(row);
    row.querySelector("input")?.focus();
  };
})();
