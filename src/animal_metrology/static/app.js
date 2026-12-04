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
  var sampleButton = byId('sample-button');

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
    sampleButton.classList.remove('selected');
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    byId('input-preview').src = previewUrl;
    byId('input-name').textContent = file.name;
    byId('input-preview-wrap').hidden = false;
    button.disabled = false;
    byId('result-badge').textContent = '圖片已就緒';
    message('', false);
  }

  function setBusy(value) {
    busy = value;
    button.disabled = value || (!file && !sampleId);
    sampleButton.disabled = value;
    upload.disabled = value;
    byId('analyze-button-label').textContent = value ? '分析中，請稍候' : '開始自動量測';
    byId('busy-state').hidden = !value;
    if (value) {
      byId('empty-state').hidden = true;
      byId('result-content').hidden = true;
      byId('result-badge').textContent = '正在處理';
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
      label.textContent = valid ? '已量測' : '不可量測';
      td.appendChild(label);
      if (row.reason) { var reason = document.createElement('div'); reason.className = 'reason'; reason.textContent = String(row.reason); td.appendChild(reason); }
      tr.appendChild(td); body.appendChild(tr);
    });
  }

  function renderResult(payload) {
    var result = payload.result || {};
    var artifacts = payload.artifacts || {};
    var animals = result.animals || [];
    var rows = rowsFromMeasurements(result.measurements);
    byId('animal-count').textContent = String(animals.length);
    var measurable = rows.filter(function (row) { return row.measurement_type === 'inter_eye' && typeof row.distance_px === 'number' && Number.isFinite(row.distance_px); }).length;
    byId('measurable-count').textContent = String(measurable);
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
    byId('result-badge').textContent = '分析完成';
  }

  upload.addEventListener('change', function () { chooseFile(upload.files[0]); });
  var zone = byId('upload-zone');
  ['dragenter', 'dragover'].forEach(function (event) { zone.addEventListener(event, function (e) { e.preventDefault(); if (!busy) zone.classList.add('drag-over'); }); });
  ['dragleave', 'drop'].forEach(function (event) { zone.addEventListener(event, function (e) { e.preventDefault(); zone.classList.remove('drag-over'); }); });
  zone.addEventListener('drop', function (e) { chooseFile(e.dataTransfer.files[0]); });

  sampleButton.addEventListener('click', function () {
    if (busy) return;
    file = null; sampleId = '555705'; upload.value = '';
    sampleButton.classList.add('selected');
    if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
    byId('input-preview').src = '/api/samples/555705/image';
    byId('input-name').textContent = 'COCO 555705 · 開發示範圖';
    byId('input-preview-wrap').hidden = false;
    button.disabled = false;
    byId('result-badge').textContent = '圖片已就緒';
    message('', false);
  });

  button.addEventListener('click', async function () {
    if (busy || (!file && !sampleId)) return;
    message('', false); setBusy(true);
    try {
      var options = {method: 'POST'};
      var url;
      if (sampleId) { url = '/api/analyze/sample/' + sampleId; }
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
      byId('result-badge').textContent = '需要重試';
      byId('empty-state').hidden = false;
    } finally { setBusy(false); }
  });

  fetch('/health').then(function (response) { if (!response.ok) throw new Error('offline'); return response.json(); }).then(function () {
    byId('service-status').textContent = '服務已連線'; byId('service-status').className = 'service-state online';
  }).catch(function () { byId('service-status').textContent = '服務未連線'; byId('service-status').className = 'service-state error'; });
  fetch('/api/samples').then(function (response) { if (!response.ok) throw new Error('unavailable'); return response.json(); }).then(function (payload) {
    if (payload.limits && Number.isFinite(payload.limits.max_upload_bytes)) {
      maxUploadBytes = payload.limits.max_upload_bytes;
      byId('upload-limit-text').textContent = 'JPEG、PNG、WebP · 上限 ' + (maxUploadBytes / 1024 / 1024).toLocaleString() + ' MB';
    }
  }).catch(function () { /* Server-side limits remain authoritative. */ });
})();
