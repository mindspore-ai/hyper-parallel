const assert = require('node:assert/strict');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');

async function checkFlag(page) {
    const interval = page.locator('[data-flag-interval]').first();
    await interval.click();
    await page.locator('[data-flag-interval]').nth(1).waitFor();
    await interval.click({button:'right'});
    await page.click('[data-pp=flag-rename]');
    await page.fill('[data-pp=flag-editor-name]', '分段验证');
    await page.click('[data-pp=flag-editor-save]');
    await interval.click({button:'right'});
    await page.click('[data-pp=flag-copy]');
    await interval.click({button:'right'});
    await page.keyboard.press('c');
    const values = await page.evaluate(() => window.copied);
    assert.equal(values.length, 2);
    assert.ok(values[0].includes('Flag 区间 · 分段验证') && values[0].includes('持续时间(us)'));
    assert.ok(values[0] === values[1]);
    const scope = JSON.parse(values[0].split('证据范围: ')[1]);
    assert.ok(scope.end > scope.start && scope.lanes.length && scope.refs.length <= 24);
    await page.locator('[data-flag-id]').first().click({button:'right'});
    assert.ok(await page.isHidden('[data-pp=flag-copy]'));
    await page.click('[data-pp=flag-delete]');
}

async function timelineState(page) {
    return page.evaluate(() => {
        const get = key => document.querySelector(`[data-pp="${key}"]`);
        return {step:get('step').value, zoom:get('zoom-label').textContent, chart:{...get('chart').dataset},
            selection:get('selection-controls').hidden, scroll:[get('scroll').scrollLeft,get('scroll').scrollTop],
            navigation:get('match-nav').hidden, cursor:get('match-count').textContent,
            marks:[...document.querySelectorAll('[data-issue]')].map(node => [node.dataset.issue,node.dataset.index,node.getAttribute('x')])};
    });
}

async function checkCases(page, width) {
    await page.setViewportSize({width,height:960});
    const panel = page.locator('#course-panel');
    if (!await panel.isVisible()) await page.click('[data-pp=assistant-open]');
    assert.deepEqual(await panel.locator('h2').allTextContents(), ['寻找问题区间','常用优化方向']);
    const dialog = page.locator('#case-dialog');
    let views = 0;
    const groups = [
        ['SC-1','找空闲多的',['SC-1']],['SC-2','找连续短的',['SC-2']],['SC-3','找耗时长的',['SC-3']],
        ['M1','找可切分的',['TP-1','TP-2']],['M2','找不均衡的',['DP-1','CP-1','EP-1','PP-1','PP-8']],
        ['M3','找未掩盖的',['DP-2','CP-2','EP-2']],
    ];
    assert.deepEqual(await panel.locator('[data-case]').allTextContents(),groups.map(group => group[1]));
    const picker = dialog.locator('#case-picker');
    for (const [key,label,ids] of groups) {
        const button = panel.locator(`[data-case="${key}"]`);
        const before = await timelineState(page);
        await button.click();
        assert.equal(await button.getAttribute('aria-pressed'),'true');
        assert.ok((await panel.locator('.course-info').innerText()).includes('当前筛选下'),key);
        assert.ok(await dialog.isHidden());
        assert.deepEqual(await timelineState(page),before,key);
        if (process.env.CASE_SHOTS && key === 'M2') await panel.screenshot({path:path.join(process.env.CASE_SHOTS,`${width}-panel.png`)});
        await panel.locator(`[data-explain="${key}"]`).click();
        await dialog.waitFor();
        assert.equal(await dialog.locator('#case-title').innerText(),label);
        assert.equal(await picker.isVisible(),ids.length>1);
        assert.deepEqual(await picker.locator('option').evaluateAll(items=>items.map(item=>item.value)),ids);
        for (const id of ids) {
            if (id !== ids[0]) await picker.selectOption(id);
            if (await dialog.locator('#sample-content').isHidden()) await dialog.locator('#case-toggle').click();
            const counts = await dialog.locator('canvas').evaluateAll(nodes => nodes.map(canvas => {
                const pixels = canvas.getContext('2d').getImageData(268,74,canvas.width-268,canvas.height-74).data;
                let painted = 0;
                for (let offset=0; offset<pixels.length; offset+=4) {
                    if (pixels[offset+3] && Math.max(...pixels.subarray(offset,offset+3))-Math.min(...pixels.subarray(offset,offset+3)) > 40) painted++;
                }
                return painted;
            }));
            assert.equal(counts.length,id === 'EP-1' ? 4 : 2,id);
            assert.ok(counts.every(count => count > 100),id);
            views += counts.length;
            assert.equal(await dialog.locator('img').count(),0);
            assert.equal(await dialog.locator('.diagram').count(),2);
            assert.ok(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth+1 && !node.innerText.includes('undefined')),id);
            if (process.env.CASE_SHOTS && ['SC-1','PP-8'].includes(id)) {
                await dialog.evaluate(node => node.scrollTop = 0);
                await page.screenshot({path:path.join(process.env.CASE_SHOTS,`${width}-${id}.png`)});
            }
        }
        await page.keyboard.press('Escape');
        await dialog.waitFor({state:'hidden'});
        assert.equal(await button.getAttribute('aria-pressed'),'true');
        assert.deepEqual(await timelineState(page),before,key);
    }
    await page.click('[data-direction=S1]');
    assert.equal(await panel.locator('[data-case][aria-pressed=true]').count(),0);
    const marked = await timelineState(page);
    assert.equal(marked.navigation,false);
    for (const [key] of groups) {
        await panel.locator(`[data-case="${key}"]`).click();
        assert.deepEqual(await timelineState(page),marked,key);
    }
    await page.click('[data-pp=clear-issues]');
    assert.equal(await panel.locator('.course-info').textContent(),'');
    assert.equal(await page.locator('[data-issue]').count(),0);
    console.log({width,views,preserved:marked.marks.length});
}

async function main(file) {
    const browser = await chromium.launch({executablePath:process.env.CHROMIUM_BIN});
    try {
        const page = await browser.newPage({offline:true,viewport:{width:1680,height:960}});
        const errors = [];
        page.on('pageerror',error => {errors.push(error.message); console.error(error.message.slice(0,200));});
        await page.addInitScript(() => {
            window.copied = [];
            Object.defineProperty(navigator,'clipboard',{value:{writeText:async text => window.copied.push(text)}});
        });
        page.setDefaultTimeout(10000);
        await page.goto(pathToFileURL(path.resolve(file)).href,{timeout:180000});
        await page.waitForSelector('#pp-schedule:is([data-ready=true],[data-ready=error])',{state:'attached',timeout:120000});
        assert.equal(await page.locator('#pp-schedule').getAttribute('data-ready'),'true',await page.locator('[data-pp=loading]').textContent());
        await checkFlag(page);
        await checkCases(page,1680);
        await checkCases(page,412);
        assert.deepEqual(errors,[]);
    } finally { await browser.close(); }
}

main(process.argv[2]).catch(error => {console.error(error.stack.slice(0,950)); process.exitCode = 2;});
