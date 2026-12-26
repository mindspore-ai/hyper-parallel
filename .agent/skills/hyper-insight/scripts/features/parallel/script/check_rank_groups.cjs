const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');

async function check(page, width) {
  await page.setViewportSize({width, height: 960});
  const fixture = await page.evaluate(() => {
    const {groups, events} = window.__MSINSIGHT_DATA__.data;
    const sampled = new Set(events.map(event => Number(event.rank)));
    const active = new Set([...document.querySelectorAll('input[data-domain]:enabled')].map(input => input.dataset.domain));
    const ranks = [...document.querySelectorAll('[data-rank-label]')].map(label => Number(label.dataset.rankLabel));
    const choices = groups.filter(group => group.event_count && active.has(group.domain)).map(group => ({
      id: String(group.group_id), domain: group.domain, ranks: (group.members || []).map(Number).filter(rank => sampled.has(rank))
    }));
    return ranks.map(rank => ({rank, groups: choices.filter(group => group.ranks.includes(rank))}))
      .sort((left, right) => right.groups.length - left.groups.length)[0];
  });
  if (!fixture?.groups.length) return {width, status: 'not_applicable'};
  const panel = page.locator('[data-pp="rank-groups"]');
  const label = page.locator(`[data-rank-label="${fixture.rank}"]`);
  const state = () => page.evaluate(() => ({
    ranks: [...document.querySelectorAll('[data-rank-choice]:checked')].map(input => Number(input.value)).sort((left,right) => left-right),
    domains: [...document.querySelectorAll('input[data-domain]:checked')].map(input => input.dataset.domain).sort()
  }));
  const original = await state();
  await label.hover();
  await panel.waitFor({state: 'visible', timeout: 5000});
  assert.deepEqual(await panel.locator('th').allTextContents(), ['选择','通信域','通信组','组ID','成员卡']);
  const first = fixture.groups.find(group => group.domain === 'PP') || fixture.groups[0];
  const second = fixture.groups.find(group => group.domain !== first.domain) || fixture.groups.find(group => group.id !== first.id);
  const toggle = async (group, button=false) => {
    const row = panel.locator('tbody tr').filter({has: page.locator('[data-rank-group]')});
    const index = await row.evaluateAll((rows, id) => rows.findIndex(item => item.querySelector('input').dataset.rankGroup === id), group.id);
    assert.ok(index >= 0, '通信组不在当前卡的表中');
    await row.nth(index).locator(button ? 'button' : 'input').click({timeout: 5000});
  };
  const verify = async groups => {
    const ranks = [...new Set(groups.flatMap(group => group.ranks))].sort((left,right) => left-right);
    const domains = [...new Set(groups.map(group => group.domain))].sort();
    assert.deepEqual(await state(), {ranks, domains});
    assert.equal(await panel.locator('input:checked').count(), groups.length);
    const shown = await page.evaluate(() => {
      const ids = new Set([...document.querySelectorAll('[data-pp="chart"] rect[data-event]')].map(node => node.dataset.event));
      return [...new Set(window.__MSINSIGHT_DATA__.data.events.filter(event => event.kind === 'communication' && ids.has(String(event.event_id))).map(event => event.domain))];
    });
    assert.ok(shown.every(domain => domains.includes(domain)), '保留了未选通信域的事件');
  };
  await toggle(first, true);
  await verify([first]);
  if (second) {
    await toggle(second);
    await verify([first, second]);
    await toggle(first);
    await verify([second]);
    await toggle(second);
  } else await toggle(first);
  assert.deepEqual(await state(), original);
  await panel.locator('[aria-label="关闭通信组"]').click();
  return {width, status: 'passed', multi: Boolean(second)};
}

async function main(files) {
  assert.ok(files.length, '请提供可信的本地 HTML 报告');
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROMIUM_BIN});
  try {
    for (const file of files) {
      const page = await browser.newPage({offline: true});
      const errors = [];
      page.on('pageerror', error => errors.push(error.name));
      await page.addInitScript(() => {globalThis.__MSINSIGHT_BENCHMARK__ = true;});
      await page.goto(pathToFileURL(path.resolve(file)).href, {timeout: 180000});
      await page.waitForFunction(() => window.__MSINSIGHT_DATA__?.data, null, {timeout: 120000});
      const desktop = await check(page, 1680);
      const mobile = await check(page, 412);
      assert.deepEqual(errors, []);
      console.log(JSON.stringify({report: path.basename(file), desktop, mobile}));
      await page.close();
    }
  } finally {
    await browser.close();
  }
}

main(process.argv.slice(2)).catch(error => {console.error(error.message.slice(0, 300)); process.exitCode = 2;});
