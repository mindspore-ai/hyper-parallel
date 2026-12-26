const liveReport = !!reportId && location.protocol === 'http:' && location.hostname === '127.0.0.1' &&
    document.querySelector('meta[name=pp-live]')?.content === reportId;
let turns = validAnalysis.history || [], currentTurn = '', sending = false, accepting = false, historyRevision;
let modelSettings;
let workDirInput;
let localOptions;
let restoreAgent;
const actionRowStyle = 'display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:end;column-gap:8px';
const actionButtonStyle = 'margin-bottom:6px;height:32px';

function addLocalAgents(catalog) {
    const storage = 'hyperinsight.agent.' + reportId;
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(storage)) || {}; } catch {}
    const panel = document.createElement('details');
    panel.open = innerHeight > 760;
    panel.style.cssText = 'padding:6px 0;border-bottom:1px solid #dae5ec;overflow:auto';
    panel.style.maxHeight = '42vh';
    const title = document.createElement('summary');
    title.style.cssText = 'font-weight:600;color:#116c69;cursor:pointer;overflow-wrap:anywhere';
    panel.append(title);
    const row = document.createElement('div');
    row.style.cssText = 'display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0 8px;padding-top:8px';
    panel.append(row);
    function menu(name,label) {
        const field = document.createElement('label');
        field.textContent = label;
        field.style.minWidth = '0';
        const input = document.createElement('select');
        input.dataset.pp = name;
        input.setAttribute('aria-label',label);
        field.append(input);
        row.append(field);
        return input;
    }
    const agent = menu('local-agent','Agent');
    const effort = menu('local-effort','思考强度');
    const model = menu('local-model','模型');
    const modelRow = document.createElement('div');
    modelRow.style.cssText = actionRowStyle + ';grid-column:1 / -1';
    const test = document.createElement('button');
    test.textContent = '测试连接';
    test.type = 'button';
    test.style.cssText = actionButtonStyle;
    model.style.height = '32px';
    const status = document.createElement('small');
    status.setAttribute('role','status');
    status.style.cssText = 'display:inline;margin:0 0 0 8px;overflow-wrap:anywhere';
    model.before(status);
    modelRow.append(model.parentElement,test);
    row.append(modelRow);
    const work = workDirInput.parentElement;
    work.before(panel);
    panel.append(work);
    localOptions = () => ({agent:agent.value,model:model.value,effort:effort.value});
    const names = {codex:'Codex',claude:'Claude Code'};
    for (const key of Object.keys(names)) if (catalog[key]) agent.add(new Option(names[key],key));
    if (Object.hasOwn(catalog,saved.agent)) agent.value = saved.agent;
    function update() {
        title.textContent = [names[agent.value],model.value || '默认模型',effort.value].filter(Boolean).join(' · ');
        status.textContent = '';
        try { localStorage.setItem(storage,JSON.stringify(localOptions())); } catch {}
    }
    function levels(value) {
        const levels = catalog[agent.value][model.value] || [];
        effort.replaceChildren(new Option('继承默认',''),...levels.map(x=>new Option(x,x)));
        if (levels.includes(value)) effort.value = value;
        effort.disabled = !levels.length;
        update();
    }
    function models(value,level) {
        const list = Object.keys(catalog[agent.value]);
        model.replaceChildren(new Option('继承默认',''),...list.map(x=>new Option(x,x)));
        if (list.includes(value)) model.value = value;
        levels(level);
    }
    agent.onchange = () => {
        currentTurn = '';
        renderTurns();
        models();
    };
    model.onchange = () => levels();
    effort.onchange = update;
    test.onclick = async () => {
        const current = localOptions();
        test.disabled = true;
        status.textContent = '测试中…';
        let message;
        try { await requestAnalysis('probe',current); message = '连接成功'; }
        catch (error) { message = error.message; }
        if (JSON.stringify(current) === JSON.stringify(localOptions())) status.textContent = message;
        test.disabled = false;
    };
    restoreAgent = options => {
        if (!options || !Object.hasOwn(catalog,options.agent)) return;
        agent.value = options.agent;
        models(options.model,options.effort);
    };
    models(saved.model,saved.effort);
}

function addWorkDirectory(defaultPath) {
    const field = document.createElement('div');
    field.style.cssText = actionRowStyle;
    const label = document.createElement('label');
    label.textContent = '工作目录';
    label.style.gridColumn = '1 / -1';
    label.htmlFor = 'pp-agent-work-dir';
    workDirInput = document.createElement('input');
    workDirInput.id = label.htmlFor;
    workDirInput.style.cssText = 'width:100%;min-width:0;height:32px;margin:6px 0;box-sizing:border-box;padding:5px 9px;border:1px solid #cad6e0;border-radius:6px;font:inherit;color:inherit';
    workDirInput.placeholder = '临时目录';
    workDirInput.spellcheck = false;
    workDirInput.autocomplete = 'off';
    workDirInput.value = workDirInput.title = defaultPath;
    workDirInput.oninput = () => { workDirInput.title = workDirInput.value; };
    const reset = document.createElement('button');
    reset.type = 'button';
    reset.textContent = '恢复默认';
    reset.style.cssText = actionButtonStyle;
    reset.onclick = () => {
        workDirInput.value = workDirInput.title = defaultPath;
        q('chat-error').textContent = '';
    };
    field.append(label,workDirInput,reset);
    q('connection').after(field);
}
let markdown;
function renderMessage(element, text) {
    if (!markdown) {
        markdown = markdownEngine({html:false, breaks:true, maxNesting:24}).disable('image');
        markdown.validateLink = url => /^https?:\/\//i.test(url);
        markdown.renderer.rules.link_open = (tokens,index,options,env,renderer) => {
            tokens[index].attrSet('rel','noopener noreferrer');
            tokens[index].attrSet('target','_blank');
            return renderer.renderToken(tokens,index,options);
        };
    }
    element.classList.add('pp-markdown');
    try { element.innerHTML = markdown.render(text); }
    catch { element.textContent = text; }
}

function showHistoryForSelection() {
    if (liveReport || accepting || !turns.length) return;
    const selected = root.dataset.ready === 'true' && rangeSelection?.issue;
    const boxes = selected && selected.direction === activeDirection ? [selected] : issueHits.map(hit => hit.box);
    const match = turns.slice().reverse().find(turn => turn.locations?.some(location =>
        boxes.some(box => (!location.direction || box.direction === location.direction) &&
            (!location.instance || location.instance === box.id) && (!location.domain || location.domain === box.domain) &&
            box.step === location.step && box.start < location.end && box.end > location.start &&
            location.lanes.some(([rank,kind]) => rank === box.rank && kind === box.kind))));
    currentTurn = match?.id || (activeDirection ? '' : turns.at(-1).id);
    renderTurns();
    if (activeDirection && !match) q('turns').textContent = '该方向暂无匹配的历史会话';
}

function renderTurns() {
    const menu = q('history'), container = q('turns');
    const sameTurn = container.dataset.turn === currentTurn;
    const previousTop = container.scrollTop;
    const follow = !sameTurn || container.scrollHeight - container.clientHeight - previousTop < 24;
    const expanded = new Map(Array.from(container.querySelectorAll('details'), node => [node.dataset.task,node.open]));
    container.dataset.turn = currentTurn;
    const labels = {queued:'排队中',running:'分析中',cancelled:'已停止',timeout:'已超时',done:'已完成',failed:'分析失败'};
    const byId = new Map(turns.map(turn => [turn.id,turn]));
    const options = [new Option(liveReport || accepting?'新会话':'历史会话','')];
    for (const turn of turns.slice().reverse()) {
        const scope = turn.locations?.[0];
        const title = scope ? `Step ${scope.step} · Rank ${scope.lanes[0][0]} · ${scope.start.toFixed(1)} μs` : turn.text.slice(0,42);
        options.push(new Option(`${labels[turn.status]} · ${title}`,turn.id));
    }
    menu.replaceChildren(...options);
    menu.value = currentTurn;
    container.replaceChildren();
    const selected = byId.get(currentTurn), chain = [], visited = new Set();
    for (let turn = selected; turn && !visited.has(turn.id); turn = byId.get(turn.parent)) {
        visited.add(turn.id); chain.unshift(turn);
    }
    for (const turn of chain) {
        const question = document.createElement('article'), reply = document.createElement('article');
        question.dataset.role = 'user';
        question.setAttribute('aria-label','你');
        reply.dataset.role = 'agent';
        reply.setAttribute('aria-label','Agent');
        const scope = turn.locations?.[0];
        const title = scope?.direction && directions[scope.direction] ? directions[scope.direction][0] + ' ' + scope.domain + '\n' : '';
        renderMessage(question, title + turn.text.split('\n').filter(line => !line.startsWith('证据范围: ')).join('\n'));
        if (turn.progress?.length) {
            const details = document.createElement('details'), title = document.createElement('summary');
            const steps = document.createElement('ol');
            details.dataset.task = turn.id;
            details.open = expanded.get(turn.id) ?? turn.status !== 'done';
            title.textContent = `分析进展 · ${turn.progress.length} 条`;
            for (const step of turn.progress) {
                const item = document.createElement('li');
                const time = new Date(step.at.replace(' ','T') + 'Z').toLocaleTimeString('zh-CN',{hour12:false});
                item.textContent = `${time}  ${step.text}`;
                steps.append(item);
            }
            details.append(title,steps);
            reply.append(details);
        }
        const body = document.createElement('div');
        body.className = 'reply-body';
        renderMessage(body, turn.answer || labels[turn.status]);
        if (turn.refs?.length) body.append('事件：' + turn.refs.join('、'));
        reply.append(body);
        container.append(question,reply);
    }
    container.scrollTop = follow ? container.scrollHeight : previousTop;
    q('stop-task').hidden = !accepting || !['queued','running'].includes(selected?.status);
    q('archive').hidden = !liveReport || !turns.some(turn => turn.status === 'done');
}

async function requestAnalysis(action, body) {
    if (!liveReport) throw new Error('离线报告不能发起请求');
    const options = body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {};
    if (action === 'ask' && modelSettings) options.headers['X-Model-Version'] = modelSettings.version;
    const response = await fetch(`/api/${reportId}/${action}`,{...options,cache:'no-store'});
    if (action === 'settings' && !response.ok) throw new Error((await response.json()).error || '无法更新配置');
    if (response.status === 409) throw new Error('模型配置已变更，请刷新页面后重试');
    if (response.status === 422) throw new Error((await response.json()).error);
    if (!response.ok) throw new Error(response.status===400?'请检查区间引用、敏感信息和消息长度':'服务不可用，请检查连接和任务状态');
    return response.json();
}

function setAgentState(state, backend) {
    accepting = ['ready','busy','wake'].includes(state);
    q('agent-notice').hidden = !['offline','unconfigured'].includes(state);
    q('history').hidden = !accepting && !turns.length;
    q('connection').textContent = {ready:backend ? `${backend} · 按需启动` : '当前 Agent 已连接',
        unconfigured:'尚未配置模型',changed:'其他页面已更改模型，请刷新后再提问',
        busy:`${backend || '当前 Agent'} 分析中 · 可排队`,wake:'按需唤醒当前 Agent',
        offline:liveReport?'等待当前 Agent 接收 · 只读':'离线报告 · 当前对话复核',disconnected:'连接断开 · 正在重连'}[state];
    q('question').hidden = q('ask').hidden = !accepting;
    if (q('send-range').hidden === accepting) {
        q('send-range').hidden = !accepting;
        if (root.dataset.ready === 'true') positionZoomButton();
    }
}

async function watchAnalysis() {
    try {
        const requestedVersion = modelSettings?.version;
        const state = await requestAnalysis('state?revision=' + (historyRevision ?? ''));
        if (requestedVersion && requestedVersion !== modelSettings.version) return void setTimeout(watchAnalysis,100);
        if (modelSettings && !modelSettings.sync(state.settings)) {
            setAgentState('changed');
            return;
        }
        setAgentState(state.agent,state.backend);
        if (!workDirInput && typeof state.workDir === 'string') addWorkDirectory(state.workDir);
        if (state.agents && !localOptions) addLocalAgents(state.agents);
        const selector = q('chat-skill');
        const names = state.skills || [];
        if (selector.dataset.names !== JSON.stringify(names)) {
            selector.dataset.names = JSON.stringify(names);
            selector.replaceChildren(new Option('本轮不调用 Skill',''), ...names.map(name=>new Option(name,name)));
        }
        selector.hidden = !names.length || !accepting;
        if (state.turns && !sending) {
            const initial = historyRevision === undefined;
            historyRevision = state.revision;
            turns = state.turns;
            if (initial && !currentTurn) {
                currentTurn = turns.at(-1)?.id || '';
                restoreAgent?.(turns.at(-1)?.options);
            }
            renderTurns();
        }
    } catch { setAgentState('disconnected'); }
    setTimeout(watchAnalysis,1200);
}

async function sendAnalysis(text, fromRange) {
    if (!liveReport || !accepting || sending || !text.trim()) return;
    sending = q('ask').disabled = q('send-range').disabled = true;
    q('chat-error').textContent = '';
    showAnalysisTab(true);
    try {
        const parent = turns.find(turn => turn.id === currentTurn && turn.status === 'done')?.id || '';
        const selected = q('chat-skill').value;
        const question = selected && !text.startsWith('/skill ') ? `/skill ${selected}\n${text}` : text;
        const body = {text:question,parent};
        if (workDirInput) body.workDir = workDirInput.value;
        if (localOptions) body.options = localOptions();
        const result = await requestAnalysis('ask',body);
        q('chat-skill').value = '';
        if (!fromRange && q('question').value === text) q('question').value = '';
        currentTurn = result.id;
        turns.push({...result,options:body.options});
        renderTurns();
    } catch (error) { q('chat-error').textContent = error.message; }
    finally { sending = q('ask').disabled = q('send-range').disabled = false; }
}

function initializeChat() {
    const style = document.createElement('style');
    style.textContent = `
    .analysis-dock .pp-markdown,.analysis-dock article.pp-markdown{white-space:normal;min-width:0;max-width:100%;overflow-wrap:anywhere;line-height:1.65;font-size:14px}
    .analysis-dock .pp-markdown :is(p,ul,ol,pre,blockquote,table,h1,h2,h3,h4,h5,h6){margin:8px 0;line-height:1.6}
    .analysis-dock .pp-markdown :is(h1,h2,h3,h4,h5,h6){font-size:15px;color:inherit;font-weight:650}
    .analysis-dock .pp-markdown :is(ul,ol){padding-left:1.4em}
    .analysis-dock .pp-markdown :is(pre,table){display:block;width:100%;max-width:100%;overflow:auto;overscroll-behavior:contain;position:static}
    .analysis-dock .pp-markdown code{font:13px/1.5 ui-monospace,monospace;background:#173e5010;padding:1px 3px;border-radius:3px}
    .analysis-dock .pp-markdown pre{white-space:pre;overflow-wrap:normal;background:#f1f5f8;color:#21374b;padding:8px;border-radius:5px;box-sizing:border-box}
    .analysis-dock .pp-markdown pre code{background:none;padding:0}
    .analysis-dock .pp-markdown table{border-collapse:collapse;min-width:0;table-layout:auto}
    .analysis-dock .pp-markdown :is(td,th){position:static;border:1px solid #c7d7de;background:#fff;color:#203547;font-size:13px;padding:4px 8px;white-space:nowrap}
    .analysis-dock .pp-markdown th{background:#eaf1f5;font-weight:600}
    .analysis-dock .pp-markdown blockquote{padding-left:9px;border-left:3px solid #6ca69f}
    .analysis-dock .pp-markdown a{color:inherit;text-decoration:underline}
    .analysis-dock .pp-markdown>:first-child{margin-top:0}.analysis-dock .pp-markdown>:last-child{margin-bottom:0}
    .analysis-dock [data-pp=agent-notice]{font-size:14px;line-height:1.7;color:#385268;max-height:56vh;overflow:auto}
    .analysis-dock [data-pp=agent-notice] button{margin-top:10px}
    .analysis-dock [data-pp=turns] article{min-width:0;overflow:hidden}`;
    document.head.append(style);
    const notice = document.createElement('div');
    notice.dataset.pp = 'agent-notice';
    notice.hidden = true;
    notice.textContent = modelSettings ? '服务器模型服务尚未配置' : '';
    if (!liveReport) {
        const copy = document.createElement('button');
        copy.textContent = '复制选区给本机 Agent';
        copy.onclick = () => {
            if (!zoomableSelection()) {
                q('chat-error').textContent = '请先在时间轴选择区间';
                return;
            }
            q('chat-error').textContent = '';
            q('copy-range').click();
        };
        notice.append(copy);
    }
    if (modelSettings) {
        const configure = document.createElement('button');
        configure.textContent = '配置模型服务';
        configure.onclick = () => dock.querySelector('.gateway-settings').click();
        notice.append(configure);
    }
    q('connection').after(notice);
    q('chat-tab').hidden = false;
    q('chat-tab').onclick = () => showAnalysisTab(true);
    q('history').onchange = () => {
        currentTurn = q('history').value;
        restoreAgent?.(turns.find(turn => turn.id === currentTurn)?.options);
        renderTurns();
    };
    if (!liveReport) {
        setAgentState('offline');
        if (turns.length) showHistoryForSelection();
        return;
    }
    const skillSelector = document.createElement('select');
    skillSelector.dataset.pp = 'chat-skill';
    skillSelector.setAttribute('aria-label','本轮分析 Skill');
    skillSelector.hidden = true;
    q('question').before(skillSelector);
    q('ask').onclick = () => sendAnalysis(q('question').value,false);
    q('send-range').onclick = () => {
        if (zoomableSelection()) sendAnalysis(selectionText() + '\n分析一下这段区间的代码功能，性能问题和优化方案',true);
    };
    q('stop-task').onclick = async () => {
        try { await requestAnalysis('cancel',{id:currentTurn}); }
        catch (error) { q('chat-error').textContent = error.message; }
    };
    q('archive').onclick = () => {
        const count = turns.filter(turn => turn.status === 'done').length;
        if (confirm(`导出本报告全部 ${count} 条已完成问答、定位及分析建议？请确认可分享。`)) {
            const link = document.createElement('a');
            link.download = 'analysis.html'; link.href = `/api/${reportId}/archive?revision=${historyRevision}`; link.click();
        }
    };
    if (liveReport) watchAnalysis();
}
