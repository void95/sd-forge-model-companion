(function() {
    let cachedMetadata = { by_path: {}, by_filename: {} };
    // One poller per category, created on demand (Checkpoints, LoRA, VAE, Embeddings).
    const activePollers = {};
    const activeUpdatePollers = {};
    function pollerFor(store, tabType) {
        if (!store[tabType]) store[tabType] = { isPolling: false, interval: null };
        return store[tabType];
    }

    // Element-id fragment of each Extra Networks page, e.g. txt2img_lora_controls.
    const TAB_ID_FRAGMENT = {
        "Checkpoints": "checkpoints",
        "LoRA": "lora",
        "VAE": "vae",
        "Embeddings": "textual_inversion"
    };

    // Map an Extra Networks element id to the extension's category key.
    function tabTypeFromId(id) {
        id = (id || "").toLowerCase();
        if (id.includes('checkpoints')) return "Checkpoints";
        if (id.includes('textual_inversion') || id.includes('embedding')) return "Embeddings";
        if (id.includes('lora')) return "LoRA";
        if (/(^|_)vae(_|$)/.test(id)) return "VAE";
        return null;
    }

    let modalBackdrop = null;
    let baseModelDropdown = null;
    let baseModelCustomInput = null;
    // Dropdown value of "type custom"; "Other" itself is a real Civitai base model.
    const CUSTOM_BASE = '__custom__';
    let versionInput = null;
    let previewInput = null;
    let triggersInput = null;
    let urlInput = null;
    let currentModelFilepath = null;

    let selectedFileObject = null;

    function ensureModalInjected() {
        if (gradioApp().querySelector('#models-info-edit-base')) return;

        modalBackdrop = document.createElement('div');
        modalBackdrop.className = 'models-info-modal-backdrop';
        modalBackdrop.innerHTML = `
            <div class="models-info-modal">
                <h3>⚙️ Edit Model Metadata</h3>
                <div class="models-info-modal-group">
                    <label for="models-info-edit-base">Base Model</label>
                    <select id="models-info-edit-base">
                        <option value="Unknown">Unknown</option>
                    </select>
                </div>
                <div class="models-info-modal-group" id="models-info-edit-base-custom-group">
                    <label for="models-info-edit-base-custom">Custom Base Model</label>
                    <input type="text" id="models-info-edit-base-custom" placeholder="Type custom base model name..." disabled>
                </div>
                <div class="models-info-modal-group">
                    <label for="models-info-edit-version">Version</label>
                    <input type="text" id="models-info-edit-version" placeholder="e.g. v1.0, main...">
                </div>
                <div class="models-info-modal-group">
                    <label for="models-info-edit-triggers">Trigger Words</label>
                    <input type="text" id="models-info-edit-triggers" placeholder="e.g. trigger1, trigger2 (comma separated)">
                </div>
                <div class="models-info-modal-group">
                    <label for="models-info-edit-url">External Source URL</label>
                    <input type="text" id="models-info-edit-url" placeholder="e.g. https://civitai.red/models/...">
                    <label class="models-info-edit-checkbox" title="Civitai model page or a direct image link">
                        <input type="checkbox" id="models-info-edit-url-preview">
                        Load info &amp; preview from this URL on Save
                    </label>
                </div>
                <div class="models-info-modal-group">
                    <label>Preview Image</label>
                    <div class="models-info-edit-preview-row">
                        <div class="models-info-edit-thumb" id="models-info-edit-thumb" title="Drop an image here">🖼</div>
                        <div class="models-info-edit-preview-controls">
                            <div class="models-info-edit-preview-buttons">
                                <button id="models-info-edit-browse" class="models-info-modal-btn-cancel models-info-edit-choose">🖼️ Choose image…</button>
                                <button id="models-info-edit-nopreview" class="models-info-modal-btn-cancel models-info-edit-choose" title="Delete the preview and never download one for this model">🚫 No preview</button>
                            </div>
                            <div class="models-info-edit-preview-note" id="models-info-edit-preview-note">Current preview</div>
                            <input type="text" id="models-info-edit-preview" placeholder="…or paste a path, e.g. C:\\images\\my_preview.png">
                        </div>
                    </div>
                    <input type="file" id="models-info-edit-file-input" accept="image/*" style="display: none;">
                </div>
                <div class="models-info-modal-actions">
                    <button class="models-info-modal-btn-cancel" id="models-info-edit-cancel">Cancel</button>
                    <button class="models-info-modal-btn-save" id="models-info-edit-save">Save</button>
                </div>
            </div>
        `;
        gradioApp().appendChild(modalBackdrop);

        baseModelDropdown = modalBackdrop.querySelector('#models-info-edit-base');
        baseModelCustomInput = modalBackdrop.querySelector('#models-info-edit-base-custom');
        versionInput = modalBackdrop.querySelector('#models-info-edit-version');
        previewInput = modalBackdrop.querySelector('#models-info-edit-preview');
        triggersInput = modalBackdrop.querySelector('#models-info-edit-triggers');
        urlInput = modalBackdrop.querySelector('#models-info-edit-url');
        urlPreviewCheckbox = modalBackdrop.querySelector('#models-info-edit-url-preview');
        // Changing the URL ticks "load preview from it"; it can be unticked.
        urlInput.addEventListener('input', () => {
            urlPreviewCheckbox.checked = !!urlInput.value.trim() && urlInput.value.trim() !== originalUrl;
        });

        fetchBaseModelsOptions();

        baseModelDropdown.addEventListener('change', (e) => {
            if (e.target.value === CUSTOM_BASE) {
                baseModelCustomInput.disabled = false;
                baseModelCustomInput.focus();
            } else {
                baseModelCustomInput.disabled = true;
                baseModelCustomInput.value = '';
            }
        });

        // Setup file browser button trigger
        const fileInput = modalBackdrop.querySelector('#models-info-edit-file-input');
        const browseBtn = modalBackdrop.querySelector('#models-info-edit-browse');

        browseBtn.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            fileInput.click();
        });

        modalBackdrop.querySelector('#models-info-edit-nopreview').addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            removePreviewPending = true;
            selectedFileObject = null;
            previewInput.value = '';
            if (pickedPreviewUrl) { URL.revokeObjectURL(pickedPreviewUrl); pickedPreviewUrl = null; }
            setEditThumb('');
            modalBackdrop.querySelector('#models-info-edit-thumb').textContent = '🚫';
            setPreviewNote('Preview will be deleted on Save and not downloaded again');
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                pickPreviewFile(e.target.files[0]);
            }
        });

        // Drag & drop an image onto the thumbnail
        const thumb = modalBackdrop.querySelector('#models-info-edit-thumb');
        thumb.addEventListener('dragover', (e) => {
            e.preventDefault();
            thumb.classList.add('dragover');
        });
        thumb.addEventListener('dragleave', () => thumb.classList.remove('dragover'));
        thumb.addEventListener('drop', (e) => {
            e.preventDefault();
            thumb.classList.remove('dragover');
            const file = e.dataTransfer?.files?.[0];
            if (file && file.type.startsWith('image/')) pickPreviewFile(file);
        });
        thumb.addEventListener('click', () => fileInput.click());

        previewInput.addEventListener('input', () => {
            selectedFileObject = null;
            removePreviewPending = false;
            const note = modalBackdrop.querySelector('#models-info-edit-preview-note');
            note.textContent = previewInput.value.trim()
                ? 'New preview from path (applied on Save)' : 'Current preview';
        });

        modalBackdrop.querySelector('#models-info-edit-cancel').addEventListener('click', () => {
            closeMetadataModal();
        });

        modalBackdrop.querySelector('#models-info-edit-save').addEventListener('click', () => {
            saveMetadataChanges();
        });
    }

    let pickedPreviewUrl = null;
    let urlPreviewCheckbox = null;
    let originalUrl = '';
    let removePreviewPending = false;

    function setPreviewNote(text) {
        modalBackdrop.querySelector('#models-info-edit-preview-note').textContent = text;
    }

    // Show an image in the dialog's thumbnail (current preview or the new pick).
    function setEditThumb(src) {
        const thumb = modalBackdrop.querySelector('#models-info-edit-thumb');
        thumb.textContent = '';
        if (src) {
            const img = document.createElement('img');
            img.src = src;
            img.alt = '';
            thumb.appendChild(img);
        } else {
            thumb.textContent = '🖼';
        }
    }

    // A file chosen via button or drag & drop: keep it for Save and show it.
    function pickPreviewFile(file) {
        removePreviewPending = false;
        selectedFileObject = file;
        previewInput.value = '';
        if (pickedPreviewUrl) URL.revokeObjectURL(pickedPreviewUrl);
        pickedPreviewUrl = URL.createObjectURL(file);
        setEditThumb(pickedPreviewUrl);
        modalBackdrop.querySelector('#models-info-edit-preview-note').textContent =
            `New: ${file.name} (applied on Save)`;
    }

    // Image currently shown on the model's card, if any.
    function cardPreviewSrcFor(filepath) {
        const norm = (p) => (p || '').replace(/\\/g, '/').toLowerCase();
        const target = norm(filepath);
        for (const card of gradioApp().querySelectorAll('.extra-network-cards .card, .extra-networks-grid .card')) {
            const path = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text')
                || card.dataset?.path || '';
            if (norm(path) === target) return getCardPreviewSrc(card);
        }
        return '';
    }

    async function fetchBaseModelsOptions() {
        try {
            const response = await fetch('/models-info/api/base-models');
            if (response.ok) {
                const data = await response.json();
                const list = data.base_models || [];
                // The dialog may already be open: keep what is selected in it.
                const selected = getBaseModelValue();
                baseModelDropdown.innerHTML = '';
                list.forEach(m => {
                    const opt = document.createElement('option');
                    opt.value = m;
                    opt.textContent = m;
                    baseModelDropdown.appendChild(opt);
                });
                
                if (!list.includes("Unknown")) {
                    const unknownOpt = document.createElement('option');
                    unknownOpt.value = "Unknown";
                    unknownOpt.textContent = "Unknown";
                    baseModelDropdown.appendChild(unknownOpt);
                }
                const otherOpt = document.createElement('option');
                otherOpt.value = CUSTOM_BASE;
                otherOpt.textContent = "Custom (type below)";
                baseModelDropdown.appendChild(otherOpt);
                selectBaseModel(selected);
            }
        } catch (e) {
            console.error("[Model Companion] Failed to load base models options", e);
        }
    }

    // Base model chosen in the edit dialog. While the list is still loading the
    // dropdown is empty and the custom field holds the value.
    function getBaseModelValue() {
        const value = baseModelDropdown.value;
        if (value && value !== CUSTOM_BASE) return value;
        return baseModelCustomInput.value.trim() || 'Unknown';
    }

    function selectBaseModel(base) {
        const known = Array.from(baseModelDropdown.options).some(opt => opt.value === base);
        const custom = !known && base !== 'Unknown';
        baseModelDropdown.value = custom ? CUSTOM_BASE : base;
        baseModelCustomInput.value = custom ? base : '';
        baseModelCustomInput.disabled = !custom;
    }

    function openMetadataModal(filepath, meta) {
        ensureModalInjected();
        currentModelFilepath = filepath;

        const currentBase = meta?.baseModel || 'Unknown';
        const currentVersion = meta?.versionName || 'Unknown';
        const currentTriggers = (meta?.trainedWords || []).join(', ');
        const currentUrl = meta?.externalUrl || '';

        baseModelCustomInput.value = '';
        versionInput.value = (currentVersion === 'Unknown') ? '' : currentVersion;
        previewInput.value = '';
        selectedFileObject = null;
        // Reset the hidden file input so picking the same file again still fires.
        const fileInputEl = modalBackdrop.querySelector('#models-info-edit-file-input');
        if (fileInputEl) fileInputEl.value = '';
        if (pickedPreviewUrl) { URL.revokeObjectURL(pickedPreviewUrl); pickedPreviewUrl = null; }
        removePreviewPending = false;
        setEditThumb(cardPreviewSrcFor(filepath));
        if (meta?.noPreview) {
            modalBackdrop.querySelector('#models-info-edit-thumb').textContent = '🚫';
            setPreviewNote('No preview (never downloaded for this model)');
        } else {
            setPreviewNote('Current preview');
        }
        triggersInput.value = currentTriggers;
        urlInput.value = currentUrl;
        originalUrl = currentUrl.trim();
        urlPreviewCheckbox.checked = false;

        selectBaseModel(currentBase);

        modalBackdrop.classList.add('show');
    }

    function closeMetadataModal() {
        if (modalBackdrop) {
            modalBackdrop.classList.remove('show');
        }
    }

    async function saveMetadataChanges() {
        const baseVal = getBaseModelValue();

        const saveBtn = modalBackdrop.querySelector('#models-info-edit-save');
        saveBtn.disabled = true;
        saveBtn.textContent = 'Saving...';

        try {
            const formData = new FormData();
            formData.append('filepath', currentModelFilepath);
            formData.append('base_model', baseVal);
            formData.append('version_name', versionInput.value.trim() || 'Unknown');
            formData.append('trained_words', triggersInput.value.trim());
            formData.append('external_url', urlInput.value.trim());
            
            if (urlPreviewCheckbox && urlPreviewCheckbox.checked) {
                formData.append('preview_from_url', '1');
            }
            if (removePreviewPending) {
                formData.append('remove_preview', '1');
            } else if (selectedFileObject) {
                formData.append('preview_file', selectedFileObject);
            } else {
                formData.append('preview_local_path', previewInput.value.trim());
            }

            const response = await fetch('/models-info/api/edit-metadata', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            if (response.ok && result.status === 'success') {
                closeMetadataModal();
                await refreshMetadata();
                if (result.preview_path) {
                    showNewPreviewOnCards(currentModelFilepath, result.preview_path);
                } else if (result.preview_removed) {
                    removePreviewFromCards(currentModelFilepath);
                }
                if (result.preview_warning) {
                    alert(result.preview_warning);
                }
                processAllGrids();

                const refreshBtns = gradioApp().querySelectorAll('[id$="_extra_refresh_internal"]');
                refreshBtns.forEach(btn => btn.click());
            } else {
                alert(`Failed to save metadata: ${result.detail || 'Unknown error'}`);
            }
        } catch (e) {
            alert(`Error: ${e.message}`);
        } finally {
            saveBtn.disabled = false;
            saveBtn.textContent = 'Save';
        }
    }

    // Swap the card image after a new preview was saved. Forge's own card refresh
    // is not reliably reachable from here, and the browser would keep showing the
    // cached old image, so point the <img> at the new file with a fresh cache key.
    function showNewPreviewOnCards(modelPath, previewPath) {
        const norm = (p) => (p || '').replace(/\\/g, '/').toLowerCase();
        const target = norm(modelPath);
        const src = './sd_extra_networks/thumb?filename='
            + encodeURIComponent(previewPath.replace(/\\/g, '/')) + '&mtime=' + Date.now();
        gradioApp().querySelectorAll('.extra-network-cards .card, .extra-networks-grid .card').forEach(card => {
            const path = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text')
                || card.dataset?.path || '';
            if (norm(path) !== target) return;
            let img = card.querySelector('img.preview') || card.querySelector('img');
            if (!img) {
                img = document.createElement('img');
                img.className = 'preview';
                img.loading = 'lazy';
                card.insertBefore(img, card.firstChild);
            }
            img.src = src;
        });
    }

    function removePreviewFromCards(modelPath) {
        const norm = (p) => (p || '').replace(/\\/g, '/').toLowerCase();
        const target = norm(modelPath);
        gradioApp().querySelectorAll('.extra-network-cards .card, .extra-networks-grid .card').forEach(card => {
            const path = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text')
                || card.dataset?.path || '';
            if (norm(path) === target) card.querySelectorAll('img.preview').forEach(img => img.remove());
        });
    }

    // Load all metadata from API once on page load or scan finish
    async function refreshMetadata() {
        try {
            const response = await fetch('/models-info/api/metadata-all');
            if (response.ok) {
                cachedMetadata = await response.json();
                
                // Repopulate dropdown lists dynamically for all active toolbars
                gradioApp().querySelectorAll('.models-info-filter').forEach(selectEl => {
                    const controlsDiv = selectEl.closest('[id$="_controls"]');
                    const tabType = tabTypeFromId(controlsDiv ? controlsDiv.id : "");
                    populateDynamicFilters(selectEl, tabType);
                });
            }
        } catch (e) {
            console.error("[Model Companion] Failed to load metadata from backend", e);
        }
    }

    // Populate dropdown options dynamically from the loaded model metadata
    function populateDynamicFilters(selectElement, tabType) {
        const uniqueBases = new Set();
        
        // Scan cachedMetadata to collect all unique base model tags for this specific tabType
        Object.entries(cachedMetadata.by_path).forEach(([path, meta]) => {
            if (!meta.baseModel) return;
            
            const baseText = meta.baseModel.trim();
            // The backend tags every sidecar with the category it was found in.
            if (!tabType || meta.modelCategory === tabType) {
                uniqueBases.add(baseText);
            }
        });

        const sortedBases = Array.from(uniqueBases).sort();
        
        // Keep active selection value if any
        const prevValue = selectElement.value || "All";
        
        selectElement.innerHTML = '<option value="All">All Base Models</option>';
        sortedBases.forEach(baseName => {
            if (baseName !== "Unknown") {
                const opt = document.createElement('option');
                opt.value = baseName;
                opt.textContent = baseName;
                selectElement.appendChild(opt);
            }
        });

        // Always add "Unknown" as a filter option so users can group unscanned/unmatched models
        const unknownOpt = document.createElement('option');
        unknownOpt.value = "Unknown";
        unknownOpt.textContent = "Unknown";
        selectElement.appendChild(unknownOpt);

        // Restore active selection if still available
        if (uniqueBases.has(prevValue) || prevValue === "All" || prevValue === "Unknown") {
            selectElement.value = prevValue;
        }
    }

    // Helper: Find active prompt textarea in the currently selected tab
    // Works seamlessly with modern WebUI Forge structures
    function getActivePromptTextarea() {
        const isImg2Img = !!gradioApp().querySelector('#tabs button.selected, #tabs button.active')?.textContent.includes('img2img');
        const id = isImg2Img ? '#img2img_prompt textarea' : '#txt2img_prompt textarea';
        return gradioApp().querySelector(id);
    }

    // Helper: Trigger event listener on prompt textarea to notify Gradio/React of change
    function triggerInputChange(element) {
        const event = new Event('input', { bubbles: true });
        element.dispatchEvent(event);
    }

    // Dispatch rename model to backend
    async function renameModel(filepath, oldFilename) {
        const newName = prompt(`Enter new filename for ${oldFilename} (without extension):`);
        if (!newName || newName.trim() === '') return;

        try {
            const response = await fetch('/models-info/api/rename', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filepath: filepath, new_name: newName.trim() })
            });

            const result = await response.json();
            if (response.ok && result.status === 'success') {
                await refreshMetadata();
                // Click the extra network refresh button to update WebUI lists
                const refreshBtns = gradioApp().querySelectorAll('[id$="_extra_refresh_internal"]');
                refreshBtns.forEach(btn => btn.click());
            } else {
                alert(`Failed to rename: ${result.detail || 'Unknown error'}`);
            }
        } catch (e) {
            alert(`Error: ${e.message}`);
        }
    }

    // Dispatch delete model to backend
    async function deleteModel(filepath, filename) {
        if (!confirm(`Permanently delete ${filename}?\n\nThis action will delete the model and all associated preview images/metadata. It cannot be undone.`)) {
            return;
        }

        try {
            const response = await fetch('/models-info/api/delete', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filepath: filepath })
            });

            const result = await response.json();
            if (response.ok && result.status === 'success') {
                await refreshMetadata();
                // Refresh WebUI card elements
                const refreshBtns = gradioApp().querySelectorAll('[id$="_extra_refresh_internal"]');
                refreshBtns.forEach(btn => btn.click());
            } else {
                alert(`Failed to delete: ${result.detail || 'Unknown error'}`);
            }
        } catch (e) {
            alert(`Error: ${e.message}`);
        }
    }

    // Apply local client-side card filtering based on the selected base model option
    function applyLocalCardFilter(tabContainer, baseFilter) {
        const cards = tabContainer.querySelectorAll('.card');
        cards.forEach(card => {
            if (baseFilter === 'All') {
                card.style.display = '';
                return;
            }

            const cardName = card.dataset.name || card.querySelector('.name')?.textContent?.trim() || "";
            const filepath = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text') || cardName;
            const normFilepath = filepath ? filepath.replace(/\\/g, '/') : '';
            
            const meta = cachedMetadata.by_path[filepath] || cachedMetadata.by_path[normFilepath] || cachedMetadata.by_filename[cardName];
            if (!meta) {
                if (baseFilter === 'Unknown') {
                    card.style.display = '';
                } else {
                    card.style.display = 'none'; // hide if no metadata exists
                }
                return;
            }

            let base = (meta.baseModel || '').toLowerCase().trim();
            const filterLower = baseFilter.toLowerCase();

            if (base === filterLower || base.includes(filterLower)) {
                card.style.display = '';
            } else {
                card.style.display = 'none';
            }
        });
    }

    // Injected Header Toolbar (Scan & Dynamic Filter)
    function injectHeaderToolbar(controlsContainer, tabType) {
        if (controlsContainer.querySelector('.models-info-toolbar')) return;

        const toolbar = document.createElement('div');
        toolbar.className = 'models-info-toolbar';
        toolbar.innerHTML = `
            <select class="models-info-filter" title="Filter by Base Model">
                <option value="All">All Base Models</option>
            </select>
            <button class="models-info-scan-btn">🔍 Scan</button>
            <div class="models-info-inline-progress" style="display: none;">
                <div class="models-info-inline-progress-fill" style="width: 0%"></div>
                <span class="models-info-inline-progress-text">0%</span>
            </div>
            <button class="models-info-update-btn" title="Check installed models for newer versions">⬆ Updates</button>
            <div class="models-info-update-progress models-info-inline-progress" style="display: none;">
                <div class="models-info-inline-progress-fill models-info-update-progress-fill" style="width: 0%"></div>
                <span class="models-info-inline-progress-text models-info-update-progress-text">0%</span>
            </div>
        `;

        const selectEl = toolbar.querySelector('.models-info-filter');
        populateDynamicFilters(selectEl, tabType);

        // Bind local filtering selection
        selectEl.addEventListener('change', (e) => {
            const paneId = controlsContainer.id.replace('_controls', '_pane');
            const pane = gradioApp().getElementById(paneId);
            if (pane) {
                applyLocalCardFilter(pane, e.target.value);
            }
        });

        // Bind scanning click
        const scanBtn = toolbar.querySelector('.models-info-scan-btn');
        scanBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            triggerTabScan(tabType, toolbar);
        });

        // Bind update-check click
        const updateBtn = toolbar.querySelector('.models-info-update-btn');
        updateBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            triggerTabUpdateCheck(tabType, toolbar);
        });

        // Insert toolbar before the native Search input field
        const searchInput = controlsContainer.querySelector('.extra-network-control--search')
            || controlsContainer.querySelector('input[type="text"]')
            || controlsContainer.querySelector('.search');
        if (searchInput) {
            controlsContainer.insertBefore(toolbar, searchInput);
        } else {
            controlsContainer.appendChild(toolbar);
        }
    }

    // Dispatch background scan or cancel
    async function triggerTabScan(tabType, toolbarEl) {
        const isRunning = toolbarEl.dataset.running === "true";
        const endpoint = isRunning ? '/models-info/api/cancel' : '/models-info/api/scan';
        
        const payload = isRunning ? { model_type: tabType } : {
            model_type: tabType,
            scan_missing_only: false,
            base_model_filter: ["All"]
        };

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (response.ok) {
                if (!isRunning) {
                    startIsolatedPolling(tabType, toolbarEl);
                } else {
                    stopIsolatedPolling(tabType, toolbarEl);
                }
            }
        } catch (e) {
            console.error(`[Model Companion] Failed to trigger scan for ${tabType}`, e);
        }
    }

    // Real-time inline progress polling per tab
    function startIsolatedPolling(tabType, toolbarEl) {
        const poller = pollerFor(activePollers, tabType);
        if (poller.isPolling) return;

        const scanBtn = toolbarEl.querySelector('.models-info-scan-btn');
        const progressEl = toolbarEl.querySelector('.models-info-inline-progress');
        const fillEl = toolbarEl.querySelector('.models-info-inline-progress-fill');
        const textEl = toolbarEl.querySelector('.models-info-inline-progress-text');

        scanBtn.textContent = '⏹ Cancel';
        scanBtn.style.background = '#dc2626'; // red Cancel button
        toolbarEl.dataset.running = "true";
        progressEl.style.display = 'inline-flex';

        poller.isPolling = true;
        poller.interval = setInterval(async () => {
            try {
                const response = await fetch(`/models-info/api/progress/${tabType}`);
                if (response.ok) {
                    const data = await response.json();
                    
                    fillEl.style.width = `${data.percent}%`;
                    textEl.textContent = `${data.percent}%`;

                    if (!data.is_running) {
                        stopIsolatedPolling(tabType, toolbarEl);
                    }
                }
            } catch (e) {
                console.error(`[Model Companion] Error polling progress for ${tabType}`, e);
            }
        }, 500);
    }

    // Stop real-time polling
    function stopIsolatedPolling(tabType, toolbarEl) {
        const poller = pollerFor(activePollers, tabType);
        if (poller.interval) {
            clearInterval(poller.interval);
        }
        poller.isPolling = false;
        poller.interval = null;

        const scanBtn = toolbarEl.querySelector('.models-info-scan-btn');
        const progressEl = toolbarEl.querySelector('.models-info-inline-progress');
        
        scanBtn.textContent = '🔍 Scan';
        scanBtn.style.background = ''; // restore theme default
        toolbarEl.dataset.running = "false";
        progressEl.style.display = 'none';

        refreshMetadata().then(() => {
            processAllGrids();
            // Perform refresh page for the concerned extra network tab after scan complete
            const searchPattern = TAB_ID_FRAGMENT[tabType] || tabType.toLowerCase();
            const refreshBtns = gradioApp().querySelectorAll(`[id*="_${searchPattern}_"][id*="refresh"]`);
            refreshBtns.forEach(btn => {
                if (typeof btn.click === 'function') {
                    btn.click();
                }
            });
        });
    }

    // ---------------- Update Check (new versions) ----------------

    async function triggerTabUpdateCheck(tabType, toolbarEl) {
        const isRunning = toolbarEl.dataset.updating === "true";
        const endpoint = isRunning ? '/models-info/api/cancel-updates' : '/models-info/api/check-updates';

        try {
            const response = await fetch(endpoint, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_type: tabType })
            });

            if (response.ok) {
                if (!isRunning) {
                    startUpdatePolling(tabType, toolbarEl);
                } else {
                    stopUpdatePolling(tabType, toolbarEl);
                }
            }
        } catch (e) {
            console.error(`[Model Companion] Failed to trigger update check for ${tabType}`, e);
        }
    }

    function startUpdatePolling(tabType, toolbarEl) {
        const poller = pollerFor(activeUpdatePollers, tabType);
        if (poller.isPolling) return;

        const updateBtn = toolbarEl.querySelector('.models-info-update-btn');
        const progressEl = toolbarEl.querySelector('.models-info-update-progress');
        const fillEl = toolbarEl.querySelector('.models-info-update-progress-fill');
        const textEl = toolbarEl.querySelector('.models-info-update-progress-text');

        toolbarEl.dataset.updating = "true";
        updateBtn.textContent = '⏹ Cancel';
        progressEl.style.display = 'inline-flex';

        poller.isPolling = true;
        poller.interval = setInterval(async () => {
            try {
                const response = await fetch(`/models-info/api/update-progress/${tabType}`);
                if (!response.ok) return;
                const data = await response.json();

                fillEl.style.width = `${data.percent}%`;
                textEl.textContent = `${data.percent}%`;

                if (!data.is_running) {
                    stopUpdatePolling(tabType, toolbarEl, data);
                }
            } catch (e) {
                console.error(`[Model Companion] Error polling update progress for ${tabType}`, e);
            }
        }, 500);
    }

    function stopUpdatePolling(tabType, toolbarEl, data) {
        const poller = pollerFor(activeUpdatePollers, tabType);
        if (poller.interval) {
            clearInterval(poller.interval);
        }
        poller.isPolling = false;
        poller.interval = null;

        const updateBtn = toolbarEl.querySelector('.models-info-update-btn');
        const progressEl = toolbarEl.querySelector('.models-info-update-progress');

        updateBtn.textContent = '⬆ Updates';
        updateBtn.style.background = '';
        toolbarEl.dataset.updating = "false";
        progressEl.style.display = 'none';

        // Summarise + alert on available updates, then repaint cards with badges.
        const results = (data && Array.isArray(data.results)) ? data.results : [];
        const updates = results.filter(r => r.status === "update" && r.update_available);

        refreshMetadata().then(() => {
            processAllGrids();
        });

        if (updates.length > 0) {
            showUpdateResultsModal(tabType, updates);
        } else if (data) {
            console.info(`[Model Companion] ${tabType}: all models up to date.`);
        }
    }

    // ---------------- Update results modal ----------------
    // Shows title + preview image + current/new version + link per updated model.
    // Preview images are pulled from the thumbnails the WebUI already rendered on
    // each card (works across A1111/Forge without a new file-serving endpoint).

    // ---------------- Info modal (description & details) ----------------

    // Remote descriptions are HTML written by model authors: rebuild them from an
    // allowlist of harmless tags. No attributes are copied except http(s) link
    // targets, so scripts, event handlers, styles and embeds never reach the page.
    const SAFE_TAGS = new Set(['P', 'BR', 'B', 'STRONG', 'I', 'EM', 'U', 'S', 'UL', 'OL', 'LI',
        'A', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'CODE', 'PRE', 'BLOCKQUOTE', 'SPAN', 'DIV', 'HR']);
    const DROP_TAGS = new Set(['SCRIPT', 'STYLE', 'IFRAME', 'OBJECT', 'EMBED', 'IMG', 'VIDEO',
        'AUDIO', 'SVG', 'MATH', 'FORM', 'INPUT', 'BUTTON', 'TEXTAREA', 'SELECT', 'LINK', 'META', 'TEMPLATE']);

    function sanitizeDescription(html) {
        const out = document.createElement('div');
        const doc = new DOMParser().parseFromString(String(html || ''), 'text/html');
        const walk = (src, dst) => {
            src.childNodes.forEach(node => {
                if (node.nodeType === Node.TEXT_NODE) {
                    dst.appendChild(document.createTextNode(node.textContent));
                } else if (node.nodeType === Node.ELEMENT_NODE) {
                    const tag = node.tagName.toUpperCase();
                    if (DROP_TAGS.has(tag)) return;
                    if (!SAFE_TAGS.has(tag)) { walk(node, dst); return; }
                    const el = document.createElement(tag.toLowerCase());
                    if (tag === 'A') {
                        const href = node.getAttribute('href') || '';
                        if (/^https?:\/\//i.test(href)) {
                            el.href = href;
                            el.target = '_blank';
                            el.rel = 'noopener noreferrer';
                        }
                    }
                    walk(node, el);
                    dst.appendChild(el);
                }
            });
        };
        walk(doc.body, out);
        return out;
    }

    let infoBackdrop = null;

    function closeInfoModal() {
        if (infoBackdrop) {
            infoBackdrop.remove();
            infoBackdrop = null;
        }
    }

    function showInfoModal(meta, cardName, tabType) {
        closeInfoModal();
        const backdrop = document.createElement('div');
        backdrop.className = 'models-info-modal-backdrop models-info-info-backdrop';
        const modal = document.createElement('div');
        modal.className = 'models-info-modal models-info-info-modal';

        const heading = document.createElement('h3');
        heading.textContent = meta.name || cardName || 'Unknown model';
        modal.appendChild(heading);

        // Facts row: base model, version, type, source
        const facts = document.createElement('div');
        facts.className = 'models-info-info-facts';
        const addFact = (label, value) => {
            if (!value || value === 'Unknown') return;
            const chip = document.createElement('span');
            chip.className = 'models-info-info-fact';
            const l = document.createElement('b');
            l.textContent = label + ': ';
            chip.appendChild(l);
            chip.appendChild(document.createTextNode(String(value)));
            facts.appendChild(chip);
        };
        addFact('Base', meta.baseModel);
        addFact('Version', meta.versionName);
        addFact('Type', meta.type || tabType);
        addFact('Source', meta.source);
        if (facts.childNodes.length) modal.appendChild(facts);

        const addChipSection = (title, items, clickToInsert) => {
            const list = (items || []).map(x => String(x).trim()).filter(Boolean);
            if (!list.length) return;
            const sec = document.createElement('div');
            sec.className = 'models-info-info-section';
            const h = document.createElement('div');
            h.className = 'models-info-info-label';
            h.textContent = title;
            sec.appendChild(h);
            const wrap = document.createElement('div');
            wrap.className = 'models-info-info-chips';
            list.forEach(word => {
                const chip = document.createElement(clickToInsert ? 'button' : 'span');
                chip.className = 'models-info-info-chip';
                chip.textContent = word;
                if (clickToInsert) {
                    chip.title = 'Add to prompt';
                    chip.addEventListener('click', (e) => {
                        e.stopPropagation();
                        const textarea = getActivePromptTextarea();
                        if (!textarea) return;
                        const val = textarea.value.trim();
                        textarea.value = val ? `${val}, ${word}` : word;
                        triggerInputChange(textarea);
                    });
                }
                wrap.appendChild(chip);
            });
            sec.appendChild(wrap);
            modal.appendChild(sec);
        };
        if (tabType !== 'VAE') addChipSection('Trigger words (click to add)', meta.trainedWords, true);
        addChipSection('Tags', meta.tags, false);

        const descSec = document.createElement('div');
        descSec.className = 'models-info-info-section';
        const descLabel = document.createElement('div');
        descLabel.className = 'models-info-info-label';
        descLabel.textContent = 'Description';
        descSec.appendChild(descLabel);
        const desc = sanitizeDescription(meta.description);
        desc.className = 'models-info-info-description';
        if (!desc.textContent.trim()) {
            desc.textContent = meta.isUnknown ? 'No metadata yet - run a Scan first.' : 'No description available.';
            desc.classList.add('models-info-info-empty');
        }
        descSec.appendChild(desc);
        modal.appendChild(descSec);

        const actions = document.createElement('div');
        actions.className = 'models-info-modal-actions';
        const url = meta.externalUrl || '';
        if (/^https?:\/\//i.test(url)) {
            const link = document.createElement('a');
            link.className = 'models-info-update-link';
            link.href = url;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            link.textContent = 'Open source page ↗';
            actions.appendChild(link);
        }
        const closeBtn = document.createElement('button');
        closeBtn.className = 'models-info-modal-btn-cancel';
        closeBtn.textContent = 'Close';
        closeBtn.addEventListener('click', closeInfoModal);
        actions.appendChild(closeBtn);
        modal.appendChild(actions);

        backdrop.appendChild(modal);
        backdrop.addEventListener('click', (e) => { if (e.target === backdrop) closeInfoModal(); });
        const escHandler = (e) => {
            if (e.key === 'Escape') {
                closeInfoModal();
                document.removeEventListener('keydown', escHandler);
            }
        };
        document.addEventListener('keydown', escHandler);

        (gradioApp() || document.body).appendChild(backdrop);
        infoBackdrop = backdrop;
        requestAnimationFrame(() => backdrop.classList.add('show'));
    }

    let updateResultsBackdrop = null;

    function getCardPreviewSrc(card) {
        if (!card) return "";
        const img = card.querySelector('img');
        if (img && img.src) return img.src;
        // Fall back to a CSS background-image on the card or common children.
        const candidates = [card, ...card.querySelectorAll('.background-image, .card-image, .preview, [style*="background-image"]')];
        for (const el of candidates) {
            try {
                const bg = (el.style && el.style.backgroundImage) || getComputedStyle(el).backgroundImage;
                if (bg && bg !== 'none') {
                    const m = bg.match(/url\(["']?(.*?)["']?\)/i);
                    if (m && m[1]) return m[1];
                }
            } catch (e) { /* ignore */ }
        }
        return "";
    }

    function buildCardPreviewIndex() {
        const index = {};
        const add = (key, src) => { if (key && src && !index[key]) index[key] = src; };
        gradioApp().querySelectorAll('.extra-network-cards, .extra-networks-grid').forEach(container => {
            container.querySelectorAll('.card').forEach(card => {
                const src = getCardPreviewSrc(card);
                if (!src) return;
                const cardName = card.querySelector('.name')?.textContent?.trim() || card.dataset?.name || "";
                const filepath = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text')
                    || card.dataset?.path || "";
                add(filepath, src);
                if (filepath) add(filepath.replace(/\\/g, '/'), src);
                add(cardName, src);
            });
        });
        return index;
    }

    function resolvePreviewForResult(index, r) {
        const stem = (name) => (name || "").replace(/\.[^/.]+$/, "");
        const candidates = [
            r.filepath,
            r.filepath ? r.filepath.replace(/\\/g, '/') : "",
            r.filename,
            stem(r.filename),
            r.name
        ];
        for (const c of candidates) {
            if (c && index[c]) return index[c];
        }
        return "";
    }

    function closeUpdateResultsModal() {
        if (updateResultsBackdrop) updateResultsBackdrop.classList.remove('show');
    }

    async function ignoreUpdate(r) {
        try {
            const response = await fetch('/models-info/api/ignore-update', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ filepath: r.filepath, version_id: r.latest_version_id })
            });
            const result = await response.json().catch(() => ({}));
            return response.ok && result.status === 'success';
        } catch (e) {
            console.error('[Model Companion] Failed to ignore update', e);
            return false;
        }
    }

    function markResultIgnoredLocally(r) {
        const apply = (m) => {
            if (!m) return;
            m.updateAvailable = false;
            m.ignoredVersionId = r.latest_version_id;
        };
        const keys = [r.filepath, r.filepath ? r.filepath.replace(/\\/g, '/') : ""];
        keys.forEach(k => { if (k && cachedMetadata.by_path) apply(cachedMetadata.by_path[k]); });
        if (r.filename && cachedMetadata.by_filename) apply(cachedMetadata.by_filename[r.filename]);
    }

    function removeBadgeFromMatchingCards(r) {
        const stem = (n) => (n || "").replace(/\.[^/.]+$/, "");
        const targets = new Set([
            r.filepath,
            r.filepath ? r.filepath.replace(/\\/g, '/') : "",
            r.filename,
            stem(r.filename),
            r.name
        ].filter(Boolean));
        gradioApp().querySelectorAll('.extra-network-cards .card, .extra-networks-grid .card').forEach(card => {
            const cardName = card.querySelector('.name')?.textContent?.trim() || card.dataset?.name || "";
            const filepath = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text') || card.dataset?.path || "";
            const cardKeys = [filepath, filepath ? filepath.replace(/\\/g, '/') : "", cardName, stem(cardName)].filter(Boolean);
            if (cardKeys.some(k => targets.has(k))) {
                card.querySelector('.models-info-update-badge')?.remove();
            }
        });
    }

    function showUpdateResultsModal(tabType, updates) {
        if (updateResultsBackdrop && updateResultsBackdrop.parentNode) {
            updateResultsBackdrop.parentNode.removeChild(updateResultsBackdrop);
            updateResultsBackdrop = null;
        }

        const previewIndex = buildCardPreviewIndex();

        const backdrop = document.createElement('div');
        backdrop.className = 'models-info-modal-backdrop models-info-update-results-backdrop';

        const modal = document.createElement('div');
        modal.className = 'models-info-modal models-info-update-results-modal';

        const heading = document.createElement('h3');
        modal.appendChild(heading);

        const list = document.createElement('div');
        list.className = 'models-info-update-list';

        // Heading follows the rows that are left (after "Ignore").
        const refreshHeading = () => {
            const n = list.querySelectorAll('.models-info-update-row').length;
            heading.textContent = `⬆ ${n} update${n === 1 ? '' : 's'} available — ${tabType}`;
            if (!n) closeUpdateResultsModal();
        };

        updates.forEach(r => {
            const row = document.createElement('div');
            row.className = 'models-info-update-row';

            // Preview thumbnail
            const thumb = document.createElement('div');
            thumb.className = 'models-info-update-thumb';
            const src = resolvePreviewForResult(previewIndex, r);
            if (src) {
                const img = document.createElement('img');
                img.src = src;
                img.alt = '';
                img.loading = 'lazy';
                thumb.appendChild(img);
            } else {
                thumb.classList.add('models-info-update-thumb-empty');
                thumb.textContent = '🖼';
            }
            row.appendChild(thumb);

            // Title + versions (textContent only — values come from remote metadata)
            const info = document.createElement('div');
            info.className = 'models-info-update-info';

            const title = document.createElement('div');
            title.className = 'models-info-update-title';
            title.textContent = r.name || r.filename || 'Unknown model';
            title.title = r.filename || '';
            info.appendChild(title);

            const versions = document.createElement('div');
            versions.className = 'models-info-update-versions';
            const cur = document.createElement('span');
            cur.className = 'models-info-version-old';
            cur.textContent = r.current_version_name || '?';
            const arrow = document.createElement('span');
            arrow.className = 'models-info-version-arrow';
            arrow.textContent = '→';
            const next = document.createElement('span');
            next.className = 'models-info-version-new';
            next.textContent = r.latest_version_name || '?';
            versions.appendChild(cur);
            versions.appendChild(arrow);
            versions.appendChild(next);
            info.appendChild(versions);

            row.appendChild(info);

            // Actions: open the new version page + ignore this version
            const actionsWrap = document.createElement('div');
            actionsWrap.className = 'models-info-update-actions';

            const url = r.external_url || '';
            if (/^https?:\/\//i.test(url)) {
                const link = document.createElement('a');
                link.className = 'models-info-update-link';
                link.href = url;
                link.target = '_blank';
                link.rel = 'noopener noreferrer';
                link.textContent = 'Open ↗';
                actionsWrap.appendChild(link);
            }

            const ignoreBtn = document.createElement('button');
            ignoreBtn.className = 'models-info-update-ignore';
            ignoreBtn.textContent = 'Ignore';
            ignoreBtn.title = 'Hide this version until an even newer one is released';
            ignoreBtn.addEventListener('click', async (e) => {
                e.stopPropagation();
                ignoreBtn.disabled = true;
                ignoreBtn.textContent = 'Ignoring…';
                const ok = await ignoreUpdate(r);
                if (ok) {
                    markResultIgnoredLocally(r);
                    removeBadgeFromMatchingCards(r);
                    row.remove();
                    refreshHeading();
                } else {
                    ignoreBtn.disabled = false;
                    ignoreBtn.textContent = 'Ignore';
                    alert('Failed to ignore this version. See console for details.');
                }
            });
            actionsWrap.appendChild(ignoreBtn);

            row.appendChild(actionsWrap);

            list.appendChild(row);
        });

        modal.appendChild(list);
        refreshHeading();

        const actions = document.createElement('div');
        actions.className = 'models-info-modal-actions';
        const closeBtn = document.createElement('button');
        closeBtn.className = 'models-info-modal-btn-cancel';
        closeBtn.textContent = 'Close';
        closeBtn.addEventListener('click', closeUpdateResultsModal);
        actions.appendChild(closeBtn);
        modal.appendChild(actions);

        backdrop.appendChild(modal);

        backdrop.addEventListener('click', (e) => {
            if (e.target === backdrop) closeUpdateResultsModal();
        });
        const escHandler = (e) => {
            if (e.key === 'Escape') {
                closeUpdateResultsModal();
                document.removeEventListener('keydown', escHandler);
            }
        };
        document.addEventListener('keydown', escHandler);

        (gradioApp() || document.body).appendChild(backdrop);
        updateResultsBackdrop = backdrop;
        requestAnimationFrame(() => backdrop.classList.add('show'));
    }

    // Category of the Extra Networks tab a card lives in (null = not managed by us)
    function cardTabType(card) {
        const pane = card.closest('[id$="_pane"]');
        return pane ? tabTypeFromId(pane.id) : null;
    }

    // Inject base model badge and direct horizontal actions row above the model name banner
    function customizeCard(card, cardName, filepath) {
        const tabType = cardTabType(card);
        if (!tabType) return;

        card.classList.add('models-info-custom-card');

        // Always read the *current* metadata (refreshMetadata replaces the cache
        // after edits/scans), so badges and buttons never show stale values.
        const currentMeta = () => lookupCardMeta(cardName, filepath);
        const meta = currentMeta();

        // 3. Version Badge (beneath the name element inside card banner)
        const nameSpan = card.querySelector('.name');
        if (meta.versionName && nameSpan && nameSpan.parentElement) {
            let versionBadge = nameSpan.parentElement.querySelector('.models-info-version-badge');
            if (!versionBadge) {
                versionBadge = document.createElement('div');
                versionBadge.className = 'models-info-version-badge';
                nameSpan.after(versionBadge);
            }
            if (versionBadge.textContent !== meta.versionName) {
                versionBadge.textContent = meta.versionName;
            }
        }

        // 1. Base Model Badge (top-left)
        const baseText = (meta.baseModel || 'Unknown').trim();
        let badge = card.querySelector('.models-info-base-badge');
        if (!badge || badge.dataset.base !== baseText) {
            if (!badge) {
                badge = document.createElement('div');
                badge.className = 'models-info-base-badge';
                card.style.position = 'relative';
                card.appendChild(badge);
            }
            badge.dataset.base = baseText;
            badge.textContent = baseText;

            const base = baseText.toLowerCase();
            if (base === 'unknown') {
                badge.style.backgroundColor = '#4b5563'; // Slate gray for Unknown
                badge.style.color = '#ffffff';
            } else {
                // Generate HSL color based on base name hash
                let hash = 0;
                for (let i = 0; i < base.length; i++) {
                     hash = base.charCodeAt(i) + ((hash << 5) - hash);
                }
                const hue = Math.abs(hash % 360);
                
                // Scale lightness based on theme
                const isDark = document.body.classList.contains('dark') || document.querySelector('.dark') !== null;
                const lightness = isDark ? 35 : 75;
                badge.style.color = isDark ? '#ffffff' : '#1e293b';
                badge.style.backgroundColor = `hsl(${hue}, 70%, ${lightness}%)`;
            }
        }

        // 1b. Update-available badge (top-right) — populated by the Updates check
        const existingUpdateBadge = card.querySelector('.models-info-update-badge');
        if (meta.updateAvailable && !existingUpdateBadge) {
            const upBadge = document.createElement('div');
            upBadge.className = 'models-info-update-badge';
            upBadge.textContent = '⬆ Update';
            const latestName = meta.latestVersionName ? ` (${meta.latestVersionName})` : '';
            upBadge.title = `Newer version available${latestName} — click to open`;
            upBadge.style.cursor = 'pointer';
            upBadge.onclick = (e) => {
                e.stopPropagation();
                const m = currentMeta();
                const upUrl = m.latestVersionUrl || m.externalUrl || '';
                if (/^https?:\/\//i.test(upUrl)) window.open(upUrl, '_blank');
            };
            card.style.position = 'relative';
            card.appendChild(upBadge);
        } else if (!meta.updateAvailable && existingUpdateBadge) {
            existingUpdateBadge.remove();
        }

        // 2. Actions Row
        if (!card.querySelector('.models-info-actions-row')) {
            const actionsRow = document.createElement('div');
            actionsRow.className = 'models-info-actions-row';

            // Button 1: Open Link
            const openBtn = document.createElement('button');
            openBtn.className = 'models-info-card-btn models-info-btn-open';
            openBtn.innerHTML = '🌐';
            openBtn.title = 'Open Source Page';
            openBtn.onclick = (e) => {
                e.stopPropagation();
                const url = currentMeta().externalUrl;
                if (url) window.open(url, '_blank');
            };
            actionsRow.appendChild(openBtn);

            // Button 2: Inject Triggers
            const triggerBtn = document.createElement('button');
            triggerBtn.className = 'models-info-card-btn models-info-btn-trigger';
            triggerBtn.innerHTML = '🏷️';
            triggerBtn.title = 'Inject Trigger Words';
            // A VAE has nothing to put into a prompt.
            if (tabType === "VAE") triggerBtn.style.display = 'none';
            triggerBtn.onclick = (e) => {
                e.stopPropagation();
                const textarea = getActivePromptTextarea();
                const words = currentMeta().trainedWords;
                if (textarea && words && words.length) {
                    const triggers = words.join(', ');
                    const val = textarea.value.trim();
                    textarea.value = val ? `${val}, ${triggers}` : triggers;
                    triggerInputChange(textarea);
                }
            };
            actionsRow.appendChild(triggerBtn);

            // Button 2b: Info (description, triggers, tags)
            const infoBtn = document.createElement('button');
            infoBtn.className = 'models-info-card-btn models-info-btn-info';
            infoBtn.innerHTML = 'ℹ️';
            infoBtn.title = 'Show description & details';
            infoBtn.onclick = (e) => {
                e.stopPropagation();
                showInfoModal(currentMeta(), cardName, tabType);
            };
            actionsRow.appendChild(infoBtn);

            // Button 3: Edit Metadata
            const editBtn = document.createElement('button');
            editBtn.className = 'models-info-card-btn models-info-btn-edit';
            editBtn.innerHTML = '⚙️';
            editBtn.title = 'Edit Metadata & Preview';
            editBtn.onclick = (e) => {
                e.stopPropagation();
                openMetadataModal(filepath, currentMeta());
            };
            actionsRow.appendChild(editBtn);

            // Button 4: Rename
            const renameBtn = document.createElement('button');
            renameBtn.className = 'models-info-card-btn models-info-btn-rename';
            renameBtn.innerHTML = '✏️';
            renameBtn.title = 'Rename Model';
            renameBtn.onclick = (e) => {
                e.stopPropagation();
                renameModel(filepath, cardName);
            };
            actionsRow.appendChild(renameBtn);

            // Button 4: Delete
            const deleteBtn = document.createElement('button');
            deleteBtn.className = 'models-info-card-btn models-info-btn-delete';
            deleteBtn.innerHTML = '🗑️';
            deleteBtn.title = 'Permanently Delete Model';
            deleteBtn.onclick = (e) => {
                e.stopPropagation();
                deleteModel(filepath, cardName);
            };
            actionsRow.appendChild(deleteBtn);

            card.appendChild(actionsRow);
        }

        // Keep button states in step with the current metadata.
        const openBtnEl = card.querySelector('.models-info-btn-open');
        if (openBtnEl) openBtnEl.disabled = !meta.externalUrl;
        const triggerBtnEl = card.querySelector('.models-info-btn-trigger');
        if (triggerBtnEl) triggerBtnEl.disabled = !(meta.trainedWords && meta.trainedWords.length);
    }

    // Metadata for a card: exact path first (unique), file name only as fallback.
    function lookupCardMeta(cardName, filepath) {
        const norm = filepath ? filepath.replace(/\\/g, '/') : '';
        const found = cachedMetadata.by_path[filepath] || cachedMetadata.by_path[norm]
            || cachedMetadata.by_filename[cardName];
        const meta = found ? { ...found } : { externalUrl: "", trainedWords: [], isUnknown: true };
        if (!meta.baseModel || String(meta.baseModel).trim() === '') meta.baseModel = "Unknown";
        if (!meta.versionName || String(meta.versionName).trim() === '') meta.versionName = "Unknown";
        return meta;
    }

    // Process grids to inject headers and customize cards
    function applyNativeButtonPreference() {
        // The webui exposes user settings as global `opts` in the frontend.
        // We can't hide native buttons from CSS alone (CSS can't read a setting),
        // so we toggle a <body> class that our stylesheet keys off. Scoped in CSS
        // to .models-info-custom-card, so only cards we enhance are affected.
        try {
            if (typeof opts === "undefined") return;
            document.body.classList.toggle("models-info-hide-native-buttons",
                !!opts.models_info_hide_native_buttons);
            // Per-button visibility for the extension's own buttons. Default true
            // (show) when the setting is absent, so buttons stay visible on upgrade.
            const own = {
                open:    "models_info_show_btn_open",
                trigger: "models_info_show_btn_trigger",
                info:    "models_info_show_btn_info",
                edit:    "models_info_show_btn_edit",
                rename:  "models_info_show_btn_rename",
                delete:  "models_info_show_btn_delete",
            };
            for (const [name, key] of Object.entries(own)) {
                const show = (key in opts) ? !!opts[key] : true;
                document.body.classList.toggle("models-info-hide-btn-" + name, !show);
            }
        } catch (e) { /* opts not ready yet; will run again on the next pass */ }
    }

    function processAllGrids() {
        applyNativeButtonPreference();
        // 1. Find and inject header toolbars
        const controls = gradioApp().querySelectorAll('[id$="_controls"]');
        controls.forEach(controlEl => {
            const tabType = tabTypeFromId(controlEl.id);

            if (tabType) {
                injectHeaderToolbar(controlEl, tabType);
            }
        });

        // 2. Customize cards in every managed tab (checkpoints, lora, vae, embeddings)
        const containers = gradioApp().querySelectorAll('.extra-network-cards, .extra-networks-grid');
        containers.forEach(container => {
            const cards = container.querySelectorAll('.card');
            cards.forEach(card => {
                const nameSpan = card.querySelector('.name');
                const cardName = nameSpan?.textContent?.trim() || card.dataset?.name || "";
                const filepath = card.querySelector('.copy-path-button')?.getAttribute('data-clipboard-text') || card.dataset?.path || cardName;
                
                if (cardName) {
                    customizeCard(card, cardName, filepath);
                }
            });
        });
    }

    // Mutation Observer to scan DOM changes dynamically
    function initCardObserver() {
        const observer = new MutationObserver(() => {
            processAllGrids();
        });

        const app = gradioApp();
        if (app) {
            observer.observe(app, { childList: true, subtree: true });
        }
    }

    let initialized = false;
    async function init() {
        if (initialized) return;
        initialized = true;
        await refreshMetadata();
        processAllGrids();
        initCardObserver();
    }

    // Initialize all components
    document.addEventListener("DOMContentLoaded", init);

    // Fallback immediate initialization
    setTimeout(init, 1000);

})();
