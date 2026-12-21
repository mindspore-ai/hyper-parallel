const directions = dock.directions;
const validAnalysis = reportId && analysisData.report === reportId ? analysisData : {};
const issueIndex = new Map(Object.keys(directions).map(key => [key, []]));
const issueNotes = new Map();
let activeDirection = '', issueHits = [], indexed = false, copyTimer;
let casePanel;

function shapeKey(raw) {
    if (Array.isArray(raw)) {
        const slots = raw.some(Array.isArray) ? raw : [raw];
        if (!slots.every(slot => Array.isArray(slot) && slot.every(Number.isSafeInteger))) return '';
        raw = slots.map(slot => slot.join(',')).join(';');
    }
    if (typeof raw !== 'string') return '';
    const slots = raw.trim().replace(/^"(.*)"$/, '$1').split(';').map(slot => slot.trim());
    if (!slots.some(Boolean) || slots.some(slot => slot && !/^\d+(?:\s*,\s*\d+)*$/.test(slot))) return '';
    return slots.join(';').replace(/\s/g, '');
}

function knownStage(rank) {
    const stage = stageOf(rank);
    return /^\d+$/.test(String(stage)) ? Number(stage) : null;
}

function priorityRows(rows) {
    const patterns = new Map();
    for (const {box} of rows) {
        if (box.imported) continue;
        const event = box.events[0];
        const key = JSON.stringify([box.step,box.domain,box.group,box.metric,box.comparison ? null : box.rank,
            box.pattern ?? event.name.split('__')[0]]);
        const score = box.impact ?? (box.end-box.start);
        const previous = patterns.get(key);
        const strong = !!box.strong;
        if (!previous || (strong && !previous.strong) || (strong === previous.strong && score > previous.score)) {
            patterns.set(key,{score,strong,choice:box.comparison || box});
        }
    }
    const choices = new Set([...patterns.values()].map(item => item.choice));
    return rows.filter(({box}) => box.imported || choices.has(box.comparison || box));
}

function indexIssues() {
    if (indexed) return;
    indexed = true;
    const references = new Map();
    for (const box of validAnalysis.boxes || []) {
        for (const ref of box.refs) references.set(ref, null);
    }
    const chains = new Map(), distributed = new Map();
    const missing = {S4:0, S5:0, M1:0};
    function add(direction, first, last, evidence, domain = '', extra = {}) {
        if (!(last._end > first._start) || !Number.isFinite(last._end-first._start)) return;
        issueIndex.get(direction).push({direction, domain, step:String(first.step), rank:Number(first.rank),
            kind:first.kind, start:first._start, end:last._end, events:first === last ? [first] : [first,last], evidence, ...extra});
    }
    for (const event of data.events) {
        if (references.size && references.has(String(event.event_id))) references.set(String(event.event_id), event);
        const key = event.step + '|' + event.rank;
        if (event.kind === 'free') {
            const bounds = data.steps[event.step];
            const threshold = Math.max(100, ((bounds?.end_us - bounds?.start_us) || 0) / 1000);
            if (event._duration >= threshold && !(event._start <= Number(bounds?.start_us) || event._end >= Number(bounds?.end_us)))
                add('S6', event, event, `步内设备空闲 ${event._duration.toFixed(1)} μs，阈值 ${threshold.toFixed(1)} μs。尚不能归因于主机。`, '', {pattern:'free'});
        }
        if (event.kind === 'uncovered_communication' && event._duration >= 20)
            add('M3', event, event, `未掩盖通信 ${event._duration.toFixed(1)} μs，需核对是否有可并行计算。`, '',
                {group:event.group_id,pattern:event.name.split('__')[0]});
        if (event.kind !== 'compute') continue;
        if (!chains.has(key)) chains.set(key, []);
        chains.get(key).push(event);
    }
    for (const box of validAnalysis.boxes || []) {
        const events = box.refs.map(ref => references.get(ref));
        if (events.every(Boolean)) issueIndex.get(box.direction)?.push({...box, events, imported:true});
    }
    for (const chain of chains.values()) {
        chain.sort((first, second) => first._start - second._start);
        const repeated = new Map();
        let begin = 0;
        for (let index = 0; index < chain.length; index++) {
            const event = chain[index], name = event.name;
            if (/cross.?entropy|nllloss|logsoftmax/i.test(name)) {
                const valid = event.valid_rows ?? event.args?.valid_rows;
                const total = event.total_rows ?? event.args?.total_rows;
                const measured = Number.isSafeInteger(valid) && valid >= 0 && Number.isSafeInteger(total) && total >= valid;
                if (!measured || valid < total) add('S3', event, event, measured ? `有效行 ${valid}/${total}，需核对投影范围。` :
                    '损失相关计算，有效行数未知，需核对标签或掩码。','',{strong:measured});
            }
            if (/triu|tril|arange|linspace|rotary|causalmask|indexer|topk/i.test(name)) {
                const record = recordFor(event), indexedOp = /indexer|topk/i.test(name);
                const input = shapeKey(record?.['Input Shapes']) || shapeKey(event.input_shapes);
                const output = !input && /arange|linspace/i.test(name) &&
                    (shapeKey(record?.['Output Shapes']) || shapeKey(event.output_shapes));
                if (!input && !output) missing[indexedOp ? 'S4' : 'S5']++;
                else {
                    const basis = input ? '输入' : '输出';
                    const key = JSON.stringify([name, basis, input || output]);
                    if (!repeated.has(key)) repeated.set(key, {events:[], basis});
                    const group = repeated.get(key).events;
                    group.push(event);
                    if (indexedOp) {
                        const stage = knownStage(event.rank);
                        if (stage === null) missing.M1++;
                        else {
                            const signature = [event.step, stage, key, group.length].join('|');
                            if (!distributed.has(signature)) distributed.set(signature, []);
                            distributed.get(signature).push(event);
                        }
                    }
                }
            }
            if (!(event._duration > 0 && event._duration <= 30)) { begin = index + 1; continue; }
            const next = chain[index + 1];
            if (next && next._duration > 0 && next._duration <= 30 && next._start >= event._end &&
                next._start - event._end <= 15 && next.tid === event.tid) continue;
            if (index - begin >= 7) {
                const names = chain.slice(begin, index + 1).map(item => item.name).join(' ');
                const known = /matmul.*(relu|softmax|topk)|mul.*reduce.*(sqrt|rsqrt)|add.*norm/i.test(names);
                add(known ? 'S1' : 'S2', chain[begin], event, `连续 ${index - begin + 1} 个同流短算子，单个 ≤ 30 μs。`, '',
                    {pattern:[chain[begin].name,event.name].join('|')});
            }
            begin = index + 1;
        }
        for (const [pattern,{events:group, basis}] of repeated) {
            if (group.length < 2) continue;
            for (const event of group) add(/indexer|topk/i.test(event.name) ? 'S4' : 'S5', event, event,
                `同卡同一步出现 ${group.length} 次同名、${basis}形状相同的调用，需核实输入值与参数。`,'',{pattern});
        }
    }
    for (const key of ['S4','S5']) if (missing[key]) issueNotes.set(key, `形状不足，跳过 ${missing[key]} 次调用。`);
    if (missing.M1 || missing.S4) issueNotes.set('M1', `未比对：缺输入形状 ${missing.S4} 次，Stage 未知 ${missing.M1} 次。`);
    for (const [comparison,group] of distributed) {
        if (new Set(group.map(event => event.rank)).size < 2) continue;
        const pattern = comparison.slice(0,comparison.lastIndexOf('|')) + '|' + group.map(event => event.rank).sort().join(',');
        for (const event of group) add('M1', event, event, '同阶段多卡出现同名同形状调用，需核对数据切分。','',{comparison,pattern});
    }
    indexBalance(chains, add);
    for (const [key, boxes] of issueIndex) {
        const unique = new Map();
        for (const box of boxes) {
            const identity = [box.step,box.rank,box.kind,box.domain,box.start,box.end,box.group ?? box.events[0].group_id,issueSource(box)].join('|');
            if (!unique.has(identity) || box.reviewed) unique.set(identity, box);
        }
        const list = [...unique.values()];
        issueIndex.set(key, list);
        const button = q('directions').querySelector(`[data-direction=${key}]`);
        button.dataset.count = unique.size;
        button.dataset.candidates = list.filter(box => !box.imported).length;
        button.title = issueSummary(list);
    }
    for (const option of q('balance-kind').options) {
        const count = issueIndex.get('M2').filter(box => !option.value || box.metric === option.value).length;
        option.textContent += ` ${count}`;
    }
}

function issueSource(box) {
    return box.control ? '对照' : box.reviewed ? '复核' : box.imported ? '导入待核' : '规则候选';
}

function issueSummary(boxes) {
    const counts = {'规则候选':0,'复核':0,'对照':0};
    for (const item of boxes) {
        const source = issueSource(item.box || item);
        counts[source] = (counts[source] || 0) + 1;
    }
    return Object.entries(counts).map(([source,count]) => `${source} ${count}`).join(' · ');
}

function issueDetail(box) {
    q('insight').hidden = !box;
    if (!box) return;
    const metric = box.metric === 'arrival' ? ' · 通信到达差' : box.metric === 'compute' ? ' · 计算忙时差' : '';
    const state = issueSource(box) + metric;
    const detail = q('insight');
    detail.replaceChildren();
    for (const [label, value] of [[`${state} · Step ${box.step} · Rank ${box.rank} ${box.domain}`,box.evidence],
        ['分析结论',box.conclusion],['优化建议',box.advice || directions[box.direction][1]]]) {
        if (!value) continue;
        const heading = document.createElement('strong');
        heading.textContent = label;
        detail.append(heading,value);
    }
}

function filteredIssueLanes(boxes, metric) {
    const groups = new Set();
    for (const [id, group] of groupMap) {
        if (!selectedGroups.has(id)) continue;
        for (const domain of [group.domain || group.kind, ...(group.domain_aliases || [])]) {
            for (const rank of group.members || []) groups.add(canonicalDomain(domain) + '|' + rank);
        }
    }
    const result = [];
    for (const box of boxes) {
        if (metric && box.metric !== metric) continue;
        const row = scene.rowMap.get(box.rank);
        if (!row || box.step !== q('step').value || (box.group != null && !selectedGroups.has(String(box.group)))) continue;
        if (box.domain && (!selectedDomains.has(box.domain) || (box.kind !== 'communication' && groupMap.size &&
                !groups.has(box.domain + '|' + box.rank)))) continue;
        const lanes = new Map();
        for (const event of box.events) {
            if (!eventMatches(event)) continue;
            const lane = eventLane(row, event);
            if (!lane) continue;
            if (!lanes.has(lane)) lanes.set(lane, []);
            lanes.get(lane).push(event);
        }
        for (const [lane, events] of lanes) {
            const start = Math.min(...events.map(event => event._start));
            const end = Math.max(...events.map(event => event._end));
            result.push({box, row, lane, start, end, top:lane.eventY-4, bottom:lane.eventY+lane.eventHeight+4});
        }
    }
    return result;
}

function issueLanes() {
    const result = filteredIssueLanes(issueIndex.get(activeDirection), activeDirection === 'M2' && q('balance-kind').value);
    scene.unfoldedCount = result.length;
    const priority = q('issue-view').value === 'priority';
    const rows = priority ? priorityRows(result) : result;
    return rows.sort((first,second) => (priority && (Number(!!second.box.imported)-Number(!!first.box.imported) ||
        Number(!!second.box.strong)-Number(!!first.box.strong) ||
        (second.box.impact ?? second.end-second.start)-(first.box.impact ?? first.end-first.start))) ||
        first.start-second.start || first.top-second.top || first.end-second.end);
}

function currentIssueIndex() {
    const selection = rangeSelection || zoomHistory.at(-1)?.range;
    if (!selection?.issue) return -1;
    return scene.issueRows.findIndex(entry => entry.box === selection.issue && entry.lane.key === selection.lanes[0].key);
}

function updateIssueCursor() {
    const index = currentIssueIndex(), count = scene.issueRows.length;
    q('match-count').textContent = `${index < 0 ? '–' : index + 1} / ${count}`;
    q('match-prev').disabled = q('match-next').disabled = !count;
    scene.selectedIssue?.removeAttribute('data-current');
    scene.selectedIssue = index < 0 ? null : scene.issues.querySelector(`[data-index="${index}"]`);
    scene.selectedIssue?.setAttribute('data-current','true');
    issueDetail(scene.issueRows[index]?.box);
}

function navigateIssue(delta) {
    const rows = scene?.issueRows;
    if (!activeDirection || !rows?.length) return;
    const index = currentIssueIndex();
    const target = rows[index < 0 ? (delta > 0 ? 0 : rows.length-1) : (index+delta+rows.length)%rows.length];
    const {start,end,top,bottom} = target;
    stopKeys();
    clearPendingFlag(); clearFlagSelection();
    if (frame) cancelAnimationFrame(frame);
    frame = lastFrame = 0;
    zoomAnchor = null;
    chart.dataset.animating = 'false';
    const bounds = scroll.getBoundingClientRect(), area = chart.getBoundingClientRect();
    const scale = area.width / scene.width;
    const clipped = area.top+top*scale < Math.max(bounds.top,0) || area.top+bottom*scale > Math.min(bounds.bottom,innerHeight);
    if (clipped || start < viewStart || end > viewEnd) {
        const span = viewEnd-viewStart, center = (start+end)/2;
        [viewStart,viewEnd] = constrain(center-span/2,center+span/2);
        scroll.scrollTop = (top+bottom)*scale/2-scroll.clientHeight/2;
        const origin = chart.getBoundingClientRect().top;
        if (origin + top*scale < 0 || origin + bottom*scale > innerHeight) {
            scroll.scrollIntoView({block:'center',inline:'nearest'});
        }
    }
    targetStart = viewStart; targetEnd = viewEnd;
    hideHover();
    chooseIssue(target, true);
}

function drawIssues() {
    if (!scene) return;
    casePanel?.refresh();
    q('match-nav').hidden = !activeDirection;
    if (!activeDirection) {
        scene.issues?.replaceChildren();
        scene.issueKey = scene.issueDirection = '';
        scene.issueRows = [];
        issueHits = [];
        return;
    }
    if (!scene.issues) {
        const pattern = svg('pattern', {id:'pp-hatch',width:7,height:7,patternUnits:'userSpaceOnUse'});
        pattern.append(svg('rect',{width:7,height:7,fill:'#ff536534'}),
            svg('path',{d:'M0 7L7 0',stroke:'#b31236ad','stroke-width':1.35}));
        chart.querySelector('defs').append(pattern);
        scene.issues = svg('g',{'pointer-events':'none','clip-path':'url(#pps-plot-clip)','data-pp':'issues'});
        chart.insertBefore(scene.issues,scene.maskLayer);
    }
    if (scene.issueDirection !== activeDirection) {
        scene.issueDirection = activeDirection;
        scene.issueRows = issueLanes();
    }
    const key = [activeDirection,viewStart,viewEnd].join('|');
    if (scene.issueKey === key) { updateIssueCursor(); return; }
    scene.issueKey = key;
    const position = time => scene.left + scene.plot * (time - viewStart) / (viewEnd - viewStart);
    issueHits = [];
    const fragment = document.createDocumentFragment();
    for (const [index,entry] of scene.issueRows.entries()) {
        const {box,start,end,top,bottom} = entry;
        if (end <= viewStart || start >= viewEnd) continue;
        const left = position(Math.max(start,viewStart)), right = Math.max(left + 2, position(Math.min(end,viewEnd)));
        fragment.append(svg('rect',{x:left,y:top,width:right-left,height:bottom-top,rx:2,
            fill:box.control?'#27788310':'url(#pp-hatch)',stroke:box.control?'#518b94':'#c3163b','stroke-width':1.8,
            'data-index':index,'data-control':!!box.control,'data-source':issueSource(box),'data-metric':box.metric || '',
            'data-issue':box.direction,'data-domain':box.domain,'data-rank':box.rank,'data-reviewed':!!box.reviewed}));
        issueHits.push({...entry,left,right,top,bottom});
    }
    scene.issues.replaceChildren(fragment);
    const total = issueIndex.get(activeDirection).length;
    const multi = ['M1','M2'].includes(activeDirection);
    const missingStage = multi && [...stageLookup.values()].some(stage => stage == null);
    const unresolved = multi && data.domains?.includes('unresolved');
    const coverage = [missingStage && '部分 Stage 未识别', unresolved && '存在未定域通信',
        ...(multi ? presentation.warnings || [] : [])].filter(Boolean).join('；');
    const empty = coverage ? '证据不足，未命中不代表没有问题' : '当前规则未命中，请结合可比范围判断';
    q('issue-count').textContent = [total ? `筛选后 ${scene.unfoldedCount} 框 · 展示 ${scene.issueRows.length} 框` : empty, coverage,
        `当前窗：${issueSummary(issueHits)}`, `全报告：${q('directions').querySelector(`[data-direction=${activeDirection}]`).title}`,
        issueNotes.get(activeDirection)].filter(Boolean).join('\n');
    updateIssueCursor();
}

function selectIssue(point, zoom) {
    const hit = issueHits.filter(item => point.x >= item.left && point.x <= item.right &&
        point.y >= item.top && point.y <= item.bottom).sort((first, second) =>
        Number(!!second.box.reviewed) - Number(!!first.box.reviewed) || (first.end-first.start)-(second.end-second.start))[0];
    if (!hit) return false;
    if (zoom) {
        const {start,end} = hit;
        const margin = (end - start) * .08;
        openTimeWindow(start-margin,end+margin,zoomFocus);
        return true;
    }
    chooseIssue(hit);
    return true;
}

function chooseIssue({box,row,lane,start,end,top,bottom}, navigated=false) {
    rangeSelection = shortcutRange = {start,end,anchor:start,rightward:true,downward:true,issue:box,
        lanes:[{rank:box.rank,kind:box.kind,key:lane.key}],
        bands:[{rank:box.rank,top:(top-row.y)/row.height,bottom:(bottom-row.y)/row.height}]};
    boxEventIds = new Set(filtered.filter(event => Number(event.rank) === box.rank && eventLane(row,event) === lane &&
        event._start >= start && event._end <= end).map(event => String(event.event_id)));
    selectedId = selectedRegionId = selectedFlowId = null;
    page = 1;
    if (navigated) updateViewport();
    else { drawRange(); drawArrows(); }
    updateResults(); selectedDetails(); highlightSelection();
}

function selectionText(selection = rangeSelection, ids = [...boxEventIds], subject = '') {
    const {start,end,lanes} = selection;
    const refs = ids.length <= 24 ? ids : Array.from({length:24},(_,index) => ids[Math.round(index*(ids.length-1)/23)]);
    const scope = {report:reportId,step:q('step').value,start,end,lanes:lanes.map(lane => [lane.rank,lane.kind]),count:ids.length,refs};
    if (selection.issue) {
        const {direction,domain,id} = selection.issue;
        scope.direction = direction;
        scope.domain = domain;
        scope.instance = id || '';
    }
    const label = subject || lanes.map(lane => `Rank ${lane.rank} ${kindNames[lane.kind]} (${lane.key})`).join(', ');
    const location = locationText({start,end,ranks:[...new Set(lanes.map(lane => lane.rank))],label})
        .replace(/^Profiling: .*$/m, 'Profiling: ' + (reportId || '本地报告'));
    return location + '\n证据范围: ' + JSON.stringify(scope);
}

function showAnalysisTab(chat) {
    q('points').hidden = chat;
    q('chat').hidden = !chat;
    q('points-tab').classList.toggle('primary',!chat);
    q('chat-tab').classList.toggle('primary',chat);
    dock.expand(true);
    if (chat) showHistoryForSelection();
}

function initializeAssistant() {
    if (q('case-panel')) casePanel = initializeCaseSearch();
    q('issue-view').onchange = q('balance-kind').onchange = () => {
        if (!scene) return;
        scene.issueDirection = scene.issueKey = '';
        drawIssues();
    };
    q('match-prev').onclick = () => navigateIssue(-1);
    q('match-next').onclick = () => navigateIssue(1);
    q('point-status').hidden = true;
    q('clear-issues').disabled = q('points-tab').disabled = false;
    for (const button of q('directions').querySelectorAll('button')) {
        button.disabled = false;
        button.onclick = () => {
            casePanel?.clear();
            indexIssues();
            activeDirection = button.dataset.direction;
            q('issue-view').hidden = false;
            q('balance-kind').hidden = activeDirection !== 'M2';
            dock.showGuide(activeDirection);
            for (const item of q('directions').querySelectorAll('button')) item.setAttribute('aria-pressed',String(item===button));
            drawIssues();
        };
    }
    q('clear-issues').onclick = () => {
        casePanel?.clear();
        activeDirection = '';
        q('issue-view').hidden = true;
        q('balance-kind').hidden = true;
        dock.showGuide(null);
        for (const item of q('directions').querySelectorAll('button')) item.removeAttribute('aria-pressed');
        q('issue-count').textContent = '';
        issueDetail(null); drawIssues();
    };
    q('points-tab').onclick = () => showAnalysisTab(false);
    q('copy-range').onclick = () => {
        if (zoomableSelection()) copyEvidence(selectionText());
    };
    if (window.requestIdleCallback) window.requestIdleCallback(indexIssues);
    new ResizeObserver(() => positionZoomButton()).observe(q('assistant-body'));
}

async function copyEvidence(text) {
    const notice = q('copy-notice');
    clearTimeout(copyTimer);
    notice.hidden = false;
    try {
        await navigator.clipboard.writeText(text);
        notice.textContent = '已复制';
        copyTimer = setTimeout(() => { notice.hidden = true; },1600);
    } catch {
        const field = document.createElement('textarea'), close = document.createElement('button');
        field.readOnly = true; field.value = text; close.textContent = '关闭';
        close.onclick = () => { notice.hidden = true; };
        notice.replaceChildren('请手动复制',field,close); field.select();
    }
}
