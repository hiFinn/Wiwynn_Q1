'use strict';

// Exercise the shipped event handlers with a tiny DOM adapter; no browser or npm dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const staticRoot = path.join(__dirname, '..', 'src', 'animal_metrology', 'static');
const html = fs.readFileSync(path.join(staticRoot, 'index.html'), 'utf8');
const source = fs.readFileSync(path.join(staticRoot, 'app.js'), 'utf8');

class Element {
  constructor(tag = 'div') {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.dataset = {};
    this.listeners = new Map();
    const classes = new Set();
    this.classList = {add(value) { classes.add(value); }, remove(value) { classes.delete(value); }, contains(value) { return classes.has(value); }};
    this._text = '';
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map(child => child.textContent).join(''); }
  replaceChildren(...children) { this._text = ''; this.children = children; }
  appendChild(child) { this.children.push(child); }
  addEventListener(type, listener) { this.listeners.set(type, listener); }
  async click() { await this.listeners.get('click')?.(); }
}

async function showResult(result, sampleId = '555705') {
  const nodes = new Map([...html.matchAll(/id="([^"]+)"/g)].map(match => [match[1], new Element()]));
  const requests = [];
  const document = {
    getElementById(id) {
      assert.ok(nodes.has(id), `Rendered element ${id} must exist in shipped HTML`);
      return nodes.get(id);
    },
    createElement(tag) { return new Element(tag); }
  };
  const fetch = async url => {
    requests.push(url);
    if (url === '/health') return {ok: true, json: async () => ({status: 'ok'})};
    if (url === '/api/samples') return {ok: true, json: async () => ({samples: [
      {id: '555705', label: 'COCO 555705 · 兩隻貓', description: '已知開發回歸圖 · 非盲測'},
      {id: '333772', label: 'COCO 333772 · 兩隻貓', description: '已知開發回歸圖 · 非盲測'}
    ]})};
    assert.equal(url, '/api/analyze/sample/' + sampleId);
    return {
      ok: true,
      json: async () => ({
        result,
        artifacts: {overlay_url: '/overlay.png', csv_url: '/measurements.csv', result_url: '/result.json'}
      })
    };
  };
  vm.runInNewContext(source, {document, fetch, URL, FormData: class {}}, {filename: 'app.js'});
  // The sample buttons are populated by the authenticated API, not hardcoded HTML.
  await new Promise(resolve => setImmediate(resolve));
  const sampleButtons = nodes.get('sample-buttons').children;
  assert.equal(sampleButtons.length, 2);
  await sampleButtons.find(item => item.dataset.sampleId === sampleId).click();
  await nodes.get('analyze-button').click();
  assert.ok(requests.includes('/api/analyze/sample/' + sampleId));
  assert.equal(nodes.get('result-content').hidden, false);
  assert.equal(nodes.get('message').hidden, true);
  return nodes;
}

function fixture(status, distances, pairDistance) {
  return {
    schema_version: '1.1',
    status,
    completion: {requirements_met: status === 'complete', scope: 'detected_instances_only', accuracy_verified: false},
    animals: distances.map((_, i) => ({id: `animal_${i + 1}`})),
    measurements: {
      animals: distances.map((distance, i) => ({animal_id: `animal_${i + 1}`, inter_eye_distance_px: distance})),
      right_eye_pairs: pairDistance === undefined ? [] : [{animal_a_id: 'animal_1', animal_b_id: 'animal_2', right_eye_distance_px: pairDistance}]
    },
    warnings: []
  };
}

test('one detected animal stays insufficient and never fabricates a cross-animal measurement', async () => {
  const result = fixture('insufficient_animals', [5]);
  result.warnings = ['<img src=x onerror=alert(1)>'];
  const nodes = await showResult(result);
  assert.equal(nodes.get('result-badge').textContent, '動物數不足');
  assert.match(nodes.get('completion-detail').textContent, /1 隻.*至少需要 2 隻.*無法計算跨動物右眼距離/);
  assert.equal(nodes.get('measurement-rows').children.length, 1);
  assert.equal(nodes.get('measurement-rows').children[0].children[2].textContent, '5.00');
  assert.equal(nodes.get('warnings').children[0].tagName, 'P');
  assert.equal(nodes.get('warnings').children[0].textContent, '<img src=x onerror=alert(1)>');
});

test('no detections has an explicit state and no invented zero distance', async () => {
  const nodes = await showResult(fixture('no_supported_animals', []));
  assert.equal(nodes.get('result-badge').textContent, '未偵測到支援的動物');
  assert.equal(nodes.get('animal-count').textContent, '0');
  assert.match(nodes.get('measurement-rows').textContent, /沒有可列出的量測項目/);
  assert.doesNotMatch(nodes.get('measurement-rows').textContent, /0\.00/);
});

test('complete says items are present, preserves valid zero, and keeps the accuracy limitation visible', async () => {
  const nodes = await showResult(fixture('complete', [0, 7], 12));
  assert.equal(nodes.get('result-badge').textContent, '量測項目齊全');
  assert.equal(nodes.get('completion-summary').dataset.state, 'complete');
  assert.equal(nodes.get('measurement-rows').children[0].children[2].textContent, '0.00');
  assert.equal(nodes.get('measurement-rows').children[0].children[3].textContent, '已計算');
  assert.match(html, /class="accuracy-note">數值已計算不等於準確。/);
  assert.match(html, /只涵蓋已偵測動物；是否仍有漏檢動物未知/);
  assert.doesNotMatch(nodes.get('completion-label').textContent, /準確|成功/);
});

test('partial results retain null distances as unavailable', async () => {
  const nodes = await showResult(fixture('partial', [5, null], null));
  assert.equal(nodes.get('result-badge').textContent, '部分項目缺失');
  const rows = nodes.get('measurement-rows').children;
  assert.equal(rows.length, 3);
  assert.equal(rows[1].children[2].textContent, '—');
  assert.equal(rows[2].children[2].textContent, '—');
  assert.equal(rows[1].children[3].textContent, '不可量測');
});

test('unmeasurable results are distinct from partial and complete', async () => {
  const nodes = await showResult(fixture('unmeasurable', [null, null], null));
  assert.equal(nodes.get('result-badge').textContent, '無法量測');
  assert.equal(nodes.get('measurable-count').textContent, '0');
});

test('legacy ok is never promoted to complete', async () => {
  const result = fixture('ok', [5]);
  result.schema_version = '1.0';
  delete result.completion;
  const nodes = await showResult(result);
  assert.equal(nodes.get('result-badge').textContent, '完整性未判定');
  assert.equal(nodes.get('measurement-rows').children[0].children[2].textContent, '5.00');
});

test('a contradictory complete flag does not claim complete requirements', async () => {
  const result = fixture('complete', [5, 7], 12);
  result.completion.requirements_met = false;
  const nodes = await showResult(result);
  assert.equal(nodes.get('result-badge').textContent, '完整性未判定');
});

test('the second known regression uses its own original image and analysis endpoint', async () => {
  const nodes = await showResult(fixture('complete', [5, 7], 12), '333772');
  assert.equal(nodes.get('input-preview').src, '/api/samples/333772/image');
  assert.match(nodes.get('input-name').textContent, /333772.*已知開發回歸圖.*非盲測/);
  const buttons = nodes.get('sample-buttons').children;
  assert.equal(buttons[0].classList.contains('selected'), false);
  assert.equal(buttons[1].classList.contains('selected'), true);
});

test('unresolved instance warnings remain visible even when three distances exist', async () => {
  const result = fixture('partial', [5, 7], 12);
  result.warnings = ['頭部候選未能對應有效的動物輪廓，不能判定完成。'];
  const nodes = await showResult(result, '333772');
  assert.equal(nodes.get('result-badge').textContent, '部分項目缺失');
  assert.match(nodes.get('completion-detail').textContent, /頭部候選未解決/);
  assert.match(nodes.get('warnings').textContent, /不能判定完成/);
  assert.equal(nodes.get('measurement-rows').children.length, 3);
});
