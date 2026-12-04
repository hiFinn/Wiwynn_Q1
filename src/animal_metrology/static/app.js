(function () {
  'use strict';
  var byId = function (id) { return document.getElementById(id); };
  var file = null;
  var sampleId = null;
  var previewUrl = null;
  var busy = false;
  var maxUploadBytes = 10 * 1024 * 1024;
  var upload = byId('image-input');
  var button = byId('analyze-button');
  var sampleButtons = [];

  function setBadge(text, state) {
    var badge = byId('result-badge');
    badge.textContent = text;
    badge.dataset.state = state || '';
  }

  function message(text, isError) {
    var box = byId('message');
    box.textContent = text;
    box.className = 'message' + (isError ? ' error' : '');
    box.hidden = !text;
  }

  function chooseFile(selected) {
    if (!selected || busy) return;
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(selected.type)) {
      message('請選擇 JPEG、PNG 或 WebP 圖片。', true); return;
    }
    if (selected.size > maxUploadBytes) {
      message('圖片超過 ' + (maxUploadBytes / 1024 / 1024).toLocaleString() + ' MB，請先縮減檔案大小。', true); return;
    }
    file = selected;
    sampleId = null;
    sampleButtons.forEach(function (item) { item.classList.remove('selected'); });
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    byId('input-preview').src = previewUrl;
    byId('input-name').textContent = file.name;
    byId('input-preview-wrap').hidden = false;
    button.disabled = false;
    setBadge('圖片已就緒');
    message('', false);
  }

  function setBusy(value) {
    busy = value;
    button.disabled = value || (!file && !sampleId);
    sampleButtons.forEach(function (item) { item.disabled = value; });
    upload.disabled = value;
    byId('analyze-button-label').textContent = value ? '分析中，請稍候' : '開始自動量測';
    byId('busy-state').hidden = !value;
    if (value) {
      byId('empty-state').hidden = true;
      byId('result-content').hidden = true;
      setBadge('正在處理');
    }
  }

  function rowsFromMeasurements(measurements) {
    if (Array.isArray(measurements)) return measurements;
    var value = measurements || {};
    var result = [];
    (value.animals || []).forEach(function (row) {
      result.push({measurement_type: 'inter_eye', animal_a_id: row.animal_id, animal_b_id: row.animal_id,
        distance_px: row.inter_eye_distance_px, status: row.status, reason: row.reason});
    });
    (value.right_eye_pairs || []).forEach(function (row) {
      result.push({measurement_type: 'right_eye_pair', animal_a_id: row.animal_a_id, animal_b_id: row.animal_b_id,
        distance_px: row.right_eye_distance_px, status: row.status, reason: row.reason});
    });
    return result;
  }

  function renderRows(rows) {
    var body = byId('measurement-rows');
    body.replaceChildren();
    if (!rows.length) {
      var emptyRow = document.createElement('tr');
      var emptyCell = document.createElement('td');
      emptyCell.colSpan = 4;
      emptyCell.textContent = '沒有可列出的量測項目。請檢查圖片中是否能辨識動物。';
      emptyRow.appendChild(emptyCell); body.appendChild(emptyRow); return;
    }
    rows.forEach(function (row) {
      var tr = document.createElement('tr');
      var within = row.measurement_type === 'inter_eye' || row.measurement_type === 'within_animal';
      var distance = row.distance_px;
      var valid = typeof distance === 'number' && Number.isFinite(distance);
      var subject = within ? String(row.animal_a_id || '—') : String(row.animal_a_id || '—') + ' ↔ ' + String(row.animal_b_id || '—');
      [within ? '單隻動物雙眼' : '跨動物右眼', subject, valid ? distance.toFixed(2) : '—'].forEach(function (text) {
        var td = document.createElement('td'); td.textContent = text; tr.appendChild(td);
      });
      var td = document.createElement('td');
      var label = document.createElement('span');
      label.className = valid ? 'status-ok' : 'status-unavailable';
      label.textContent = valid ? '已計算' : '不可量測';
      td.appendChild(label);
      if (row.reason) { var reason = document.createElement('div'); reason.className = 'reason'; reason.textContent = String(row.reason); td.appendChild(reason); }
      tr.appendChild(td); body.appendChild(tr);
    });
  }

  function renderCompletion(result) {
    var completion = result.completion || {};
    var labels = {
      complete: '量測項目齊全',
      insufficient_animals: '動物數不足',
      no_supported_animals: '未偵測到支援的動物',
      partial: '部分項目缺失',
      unmeasurable: '無法量測'
    };
    var descriptions = {
      complete: '已偵測動物的雙眼距離，以及至少一組跨動物右眼距離皆可計算。',
      insufficient_animals: '只偵測到 1 隻動物；至少需要 2 隻，無法計算跨動物右眼距離。',
      no_supported_animals: '目前沒有偵測到支援的動物，因此沒有可用的動物眼距量測。',
      partial: '部分量測缺失，或仍有動物輪廓／頭部候選未解決，請查看下方距離明細與警示。',
      unmeasurable: '已偵測到動物，但沒有可用的雙眼或跨動物右眼距離。'
    };
    var state = result.status;
    // Legacy status=ok describes available values, not assignment completion.
    // Do not reconstruct completion from coverage or silently upgrade old results.
    if (!Object.prototype.hasOwnProperty.call(labels, state) ||
        (state === 'complete' && completion.requirements_met !== true)) {
      state = 'unknown';
    }
    var label = labels[state] || '完整性未判定';
    setBadge(label, state);
    byId('completion-label').textContent = label;
    byId('completion-detail').textContent = descriptions[state] || '這份結果沒有有效的完成狀態，不能據此判定量測項目是否齊全。';
    byId('completion-summary').dataset.state = state;
  }

  function renderResult(payload) {
    var result = payload.result || {};
    var artifacts = payload.artifacts || {};
    var animals = result.animals || [];
    var rows = rowsFromMeasurements(result.measurements);
    byId('animal-count').textContent = String(animals.length);
    var completion = result.completion || {};
    var measurable = Number.isInteger(completion.measurable_animals) && completion.measurable_animals >= 0 ? completion.measurable_animals :
      rows.filter(function (row) { return row.measurement_type === 'inter_eye' && typeof row.distance_px === 'number' && Number.isFinite(row.distance_px); }).length;
    byId('measurable-count').textContent = String(measurable);
    renderCompletion(result);
    byId('result-image').src = artifacts.overlay_url;
    byId('download-image').href = artifacts.overlay_url;
    byId('download-csv').href = artifacts.csv_url;
    byId('download-json').href = artifacts.result_url;
    renderRows(rows);
    byId('result-json').textContent = JSON.stringify(result, null, 2);
    var warningBox = byId('warnings');
    warningBox.replaceChildren();
    var warnings = Array.isArray(result.warnings) ? result.warnings : [];
    warnings.forEach(function (warning) { var p = document.createElement('p'); p.textContent = String(warning); warningBox.appendChild(p); });
    warningBox.hidden = !warnings.length;
    byId('empty-state').hidden = true;
    byId('result-content').hidden = false;
  }

  upload.addEventListener('change', function () { chooseFile(upload.files[0]); });
  var zone = byId('upload-zone');
  ['dragenter', 'dragover'].forEach(function (event) { zone.addEventListener(event, function (e) { e.preventDefault(); if (!busy) zone.classList.add('drag-over'); }); });
  ['dragleave', 'drop'].forEach(function (event) { zone.addEventListener(event, function (e) { e.preventDefault(); zone.classList.remove('drag-over'); }); });
  zone.addEventListener('drop', function (e) { chooseFile(e.dataTransfer.files[0]); });

  function chooseSample(sample, sampleButton) {
    if (busy) return;
    file = null; sampleId = String(sample.id); upload.value = '';
    sampleButtons.forEach(function (item) { item.classList.remove('selected'); });
    sampleButton.classList.add('selected');
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    byId('input-preview').src = '/api/samples/' + encodeURIComponent(sampleId) + '/image';
    byId('input-name').textContent = sample.label + ' · ' + sample.description;
    byId('input-preview-wrap').hidden = false;
    button.disabled = false;
    setBadge('圖片已就緒');
    message('', false);
  }

  function renderSamples(samples) {
    var container = byId('sample-buttons');
    container.replaceChildren();
    sampleButtons = [];
    samples.forEach(function (sample) {
      var item = document.createElement('button');
      item.className = 'sample-button'; item.type = 'button'; item.disabled = busy;
      item.dataset.sampleId = String(sample.id);
      var symbol = document.createElement('span'); symbol.className = 'sample-symbol'; symbol.textContent = '◫';
      var text = document.createElement('span');
      var title = document.createElement('strong'); title.textContent = sample.label;
      var detail = document.createElement('small'); detail.textContent = sample.description;
      text.appendChild(title); text.appendChild(detail);
      var arrow = document.createElement('span'); arrow.className = 'arrow'; arrow.textContent = '↗';
      item.appendChild(symbol); item.appendChild(text); item.appendChild(arrow);
      item.addEventListener('click', function () { chooseSample(sample, item); });
      sampleButtons.push(item); container.appendChild(item);
    });
  }

  button.addEventListener('click', async function () {
    if (busy || (!file && !sampleId)) return;
    message('', false); setBusy(true);
    try {
      var options = {method: 'POST'};
      var url;
      if (sampleId) { url = '/api/analyze/sample/' + encodeURIComponent(sampleId); }
      else { url = '/api/analyze'; var data = new FormData(); data.append('file', file); options.body = data; }
      var response = await fetch(url, options);
      var payload = await response.json();
      if (!response.ok) {
        var detail = typeof payload.detail === 'string' ? payload.detail : '請檢查輸入圖片後再試一次。';
        if (response.status === 503) detail = '模型尚未就緒。請依 README 完成模型下載與環境安裝後再試一次。';
        if (response.status === 429) detail = '目前有另一張圖片正在處理，請稍後再試。';
        if (response.status === 401) detail = '登入已失效，請重新整理頁面並登入。';
        throw new Error(detail);
      }
      renderResult(payload);
    } catch (error) {
      message(error.message || '連線失敗，請確認服務仍在執行。', true);
      setBadge('需要重試');
      byId('empty-state').hidden = false;
    } finally { setBusy(false); }
  });

  fetch('/health').then(function (response) { if (!response.ok) throw new Error('offline'); return response.json(); }).then(function () {
    byId('service-status').textContent = '服務已連線'; byId('service-status').className = 'service-state online';
  }).catch(function () { byId('service-status').textContent = '服務未連線'; byId('service-status').className = 'service-state error'; });
  fetch('/api/samples').then(function (response) { if (!response.ok) throw new Error('unavailable'); return response.json(); }).then(function (payload) {
    renderSamples(Array.isArray(payload.samples) ? payload.samples : []);
    if (payload.limits && Number.isFinite(payload.limits.max_upload_bytes)) {
      maxUploadBytes = payload.limits.max_upload_bytes;
      byId('upload-limit-text').textContent = 'JPEG、PNG、WebP · 上限 ' + (maxUploadBytes / 1024 / 1024).toLocaleString() + ' MB';
    }
  }).catch(function () { byId('sample-buttons').textContent = '範例暫時無法讀取，仍可上傳圖片。'; });
})();
