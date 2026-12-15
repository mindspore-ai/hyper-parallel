if (liveReport) modelSettings = (() => {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = '模型设置';
    button.setAttribute('aria-label', button.title);
    button.className = 'gateway-settings';
    button.disabled = true;
    button.innerHTML = `<svg class="lucide lucide-settings-2" aria-hidden="true" viewBox="0 0 24 24"><path d="M14 17H5"/><path d="M19 7h-9"/><circle cx="17" cy="17" r="3"/><circle cx="7" cy="7" r="3"/></svg>`;
    q('clear-issues').after(button);
    const dialog = document.createElement('dialog');
    dialog.id = 'pp-model-settings';
    dialog.setAttribute('aria-labelledby', 'pp-model-title');
    dialog.innerHTML = `
    <style>
    .analysis-dock .rail-tabs .gateway-settings,#pp-model-settings .close{display:grid;place-items:center;padding:6px;border-color:transparent;color:#3f596b}
    .analysis-dock .rail-tabs .gateway-settings:hover,#pp-model-settings .close:hover{background:#e8f4f3;color:#087f75}
    .gateway-settings svg,#pp-model-settings svg{height:18px;width:18px;stroke:currentColor;stroke-width:2;stroke-linecap:round;stroke-linejoin:round;fill:none}
    #pp-model-settings{box-sizing:border-box;width:min(448px,100vw - 24px);max-height:calc(100dvh - 32px);margin:auto;padding:22px;border:1px solid #dce5eb;border-radius:8px;background:white;color:#182e40;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif;text-align:left;box-shadow:0 14px 48px #11293926;overscroll-behavior:contain;pointer-events:auto}
    #pp-model-settings::backdrop{background:#14273962}
    #pp-model-settings *{box-sizing:border-box}
    #pp-model-settings header,#pp-model-settings footer{display:flex;align-items:center;gap:8px;padding:0;margin:0;background:none;border:0}
    #pp-model-settings header{justify-content:space-between;font-weight:650;font-size:18px}
    #pp-model-settings footer{margin-top:15px;flex-wrap:wrap}
    #pp-model-settings label{display:block;margin-top:12px;font-weight:550;min-width:0}
    #pp-model-settings .fields{display:grid;grid-template-columns:1fr 1fr;gap:10px;min-width:0}
    #pp-model-settings .model-row{display:flex;gap:6px;align-items:stretch}
    #pp-model-settings .model-row input{min-width:0}
    #pp-model-settings .model-row button{display:grid;place-items:center;padding:7px;margin-top:5px}
    #pp-model-settings small{display:block;color:#536b7d;font-size:12px;margin-top:6px;overflow-wrap:anywhere}
    #pp-model-settings [hidden]{display:none!important}
    #pp-model-settings :is(button,input,select){font:400 14px/1.5 system-ui,"Microsoft YaHei",sans-serif;color:#182e40;background:white;border:1px solid #cad6e0;border-radius:6px;padding:7px 10px}
    #pp-model-settings :is(input,select){display:block;margin-top:5px;width:100%;height:39px}
    #pp-model-settings :focus-visible{outline:2px solid #087f75;outline-offset:2px}
    #pp-model-settings button{cursor:pointer;white-space:nowrap}
    #pp-model-settings button:disabled{opacity:.52;cursor:default}
    #pp-model-settings [data-action=save]{background:#087f75;border-color:#087f75;color:white}
    #pp-model-settings [data-action=clear]{color:#ac3838;border:0;padding-inline:0}
    #pp-model-settings [data-action=test]{margin-left:auto}
    #pp-model-settings [role=status]{margin-top:14px;color:#50647a;font-size:13px;overflow-wrap:anywhere}
    #pp-model-settings [data-tone=ok]{color:#087568}
    #pp-model-settings [data-tone=error]{color:#b43530}
    @media(max-width:460px){#pp-model-settings{padding:16px}#pp-model-settings :is(input,select){font-size:16px}#pp-model-settings footer{gap:6px}}
    </style>
    <header><span id="pp-model-title">AI 模型设置</span><button class="close" title="关闭" aria-label="关闭"><svg class="lucide lucide-x" viewBox="0 0 24 24" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg></button></header>
    <label>Codex Agent · Base URL<select name="base" required></select></label>
    <label>API Key<input name="key" type="password" autocomplete="new-password" maxlength="4096" spellcheck="false"></label>
    <label for="pp-model-id">模型名称</label>
    <div class="model-row"><input name="model" list="pp-model-list" id="pp-model-id" autocomplete="off" placeholder="选择或手填模型 ID" spellcheck="false" maxlength="160" required><datalist id="pp-model-list"></datalist>
    <button data-action="models" title="获取模型目录" aria-label="获取模型目录"><svg class="lucide lucide-refresh-cw" aria-hidden="true" viewBox="0 0 24 24"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg></button></div>
    <select name="catalog" aria-label="可用模型" hidden></select>
    <div class="fields"><label>思考强度<select name="effort"><option value="">模型默认</option><option value="none">关闭</option><option value="minimal">最低</option><option value="low">低</option><option value="medium">中</option><option value="high">高</option><option value="xhigh">极高</option></select></label>
    <label>上下文长度<input name="context" type="number" min="4096" max="2000000" step="1" placeholder="默认 · tokens"></label></div>
    <small data-policy></small>
    <div role="status" aria-live="polite"></div>
    <footer><button data-action="clear">清除配置</button><button data-action="test">测试连接</button><button data-action="save" disabled>保存并启用</button></footer>`;
    document.body.append(dialog);
    const field = name => dialog.querySelector(`[name=${name}]`);
    const action = name => dialog.querySelector(`[data-action=${name}]`);
    const status = dialog.querySelector('[role=status]');
    let active, tested, busy = false;
    function note(text, tone = '') {
        status.textContent = text;
        status.dataset.tone = tone;
    }
    function controls() {
        for (const item of dialog.querySelectorAll('input,select,button')) item.disabled = busy;
        if (!active.customBase && !active.gateways.length) {
            for (const item of dialog.querySelectorAll('input,select,[data-action=test],[data-action=models]')) item.disabled = true;
        }
        action('save').disabled = busy || !tested;
    }
    function resetCatalog() {
        dialog.querySelector('datalist').replaceChildren();
        field('catalog').replaceChildren();
        field('catalog').hidden = true;
    }
    function edited(event) {
        if (event?.target === field('base')) field('key').value = '';
        if (['base','key'].includes(event?.target.name)) resetCatalog();
        if (event?.target === field('catalog')) field('model').value = field('catalog').value;
        if (event?.target === field('model')) field('catalog').value = field('model').value;
        tested = null;
        const reuse = active.configured && active.base === field('base').value.trim().replace(/\/+$/, '');
        field('key').placeholder = reuse ? '已保存，留空沿用原密钥' : '输入 API Key';
        field('key').required = !reuse;
        dialog.querySelector('[data-policy]').textContent = active.customBase ? '由服务器访问模型网关。请仅填写符合数据安全要求的 HTTPS 地址。' :
            active.gateways.length ? '仅限服务端批准的网关。' : '服务端已限制网关访问，请联系管理员。';
        note(active.configured ? '配置变更后，所有报告将使用新会话。' : '同一服务的报告共用配置。测试只发送一条短消息。');
        controls();
    }
    button.onclick = () => {
        resetCatalog();
        field('effort').value = active.effort || '';
        field('context').value = active.context || '';
        const base = document.createElement(active.customBase ? 'input' : 'select');
        base.name = 'base';
        base.required = true;
        if (active.customBase) {
            base.type = 'url';
            base.placeholder = 'https://gateway.example.com/v1';
            base.maxLength = 512;
            base.spellcheck = false;
            base.autocomplete = 'off';
        } else {
            for (const address of active.gateways) base.add(new Option(address,address));
            if (!active.gateways.length) base.add(new Option('无可用网关',''));
        }
        if (active.base) base.value = active.base;
        field('base').replaceWith(base);
        field('model').value = active.model || '';
        field('key').value = '';
        action('clear').hidden = !active.configured && !active.warning;
        edited();
        if (active.warning) note(active.warning, 'error');
        dialog.showModal();
        field('base').focus();
    };
    dialog.oninput = edited;
    action('models').onclick = async () => {
        if (busy || !field('base').reportValidity() || !field('key').reportValidity()) return;
        const config = {base:field('base').value, key:field('key').value, mode:'codex'};
        busy = true;
        controls();
        resetCatalog();
        note('正在获取模型目录…');
        try {
            const {models} = await requestAnalysis('settings',{action:'models',version:active.version,config});
            const menu = field('catalog');
            menu.replaceChildren(new Option(`选择模型（${models.length} 个）`,''));
            for (const name of models) {
                menu.add(new Option(name,name));
                dialog.querySelector('datalist').append(new Option(name,name));
            }
            if (models.includes(field('model').value)) menu.value = field('model').value;
            menu.hidden = false;
            note(`网关返回 ${models.length} 个模型。`, 'ok');
        } catch (error) { note(error.message,'error'); }
        finally { busy = false; controls(); }
    };
    field('key').onkeydown = event => {
        if (event.key === 'Enter') { event.preventDefault(); action('models').click(); }
    };
    dialog.onkeydown = event => event.stopPropagation();
    dialog.oncancel = event => { if (busy) event.preventDefault(); };
    dialog.onclose = () => { field('key').value = ''; tested = null; };
    dialog.querySelector('.close').onclick = () => dialog.close();
    for (const command of ['test','save','clear']) action(command).onclick = async () => {
        if (busy) return;
        const data = {action:command,version:active.version};
        if (command === 'clear') {
            if (!confirm('清除本服务的模型认证？所有报告将暂停在线问答，旧历史仍保留在服务器。')) return;
        } else {
            data.config = {mode:'codex'};
            for (const name of ['base','model','key','effort','context']) {
                if (!field(name).reportValidity()) return;
                data.config[name] = field(name).value;
            }
            if (command === 'save') Object.assign(data,tested);
        }
        busy = true;
        controls();
        note(command === 'test' ? '正在测试连接…' : '正在更新配置…');
        try {
            const result = await requestAnalysis('settings', data);
            if (command === 'test') {
                tested = result;
                note('连接成功，可在 5 分钟内保存。', 'ok');
            } else {
                active = result;
                dialog.close();
                turns = [];
                currentTurn = '';
                historyRevision = undefined;
                renderTurns();
                setAgentState(active.configured ? 'ready' : 'unconfigured', 'Codex CLI');
                showAnalysisTab(true);
                if (active.configured) q('question').focus();
            }
        } catch (error) {
            tested = null;
            note(error instanceof SyntaxError ? '无法更新配置，请检查连接。' : error.message, 'error');
        } finally {
            busy = false;
            controls();
        }
    };
    return {
        get version() { return active?.version; },
        sync(settings) {
            if (!settings || (active && active.version !== settings.version)) return false;
            active = settings;
            button.disabled = false;
            button.title = active.configured ? `模型设置 · ${active.model}` : '模型设置';
            return true;
        }
    };
})();
