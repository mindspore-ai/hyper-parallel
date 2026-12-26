function balanceWindow(chain, start, end, match = null) {
    if (!chain?.length || !Number.isFinite(start) || !Number.isFinite(end) || end <= start) return null;
    let low = 0, high = chain.length;
    while (low < high) {
        const middle = Math.floor((low + high) / 2);
        if (chain[middle]._start < start) low = middle + 1;
        else high = middle;
    }
    const events = [];
    let busy = 0, covered = start, last;
    for (let index = low; index < chain.length && chain[index]._start < end; index++) {
        const event = chain[index];
        if (event._end > end || !(event._end > event._start) || (match && !match.test(event.name))) continue;
        events.push(event);
        if (event._end > covered) {
            busy += event._end - Math.max(covered, event._start);
            covered = event._end;
            last = event;
        }
    }
    return events.length ? {first:events[0], last, busy, events, start, end} : null;
}

function balanceEvidence(domain, windows) {
    const rules = {
        CP: [/attention|flashattn|indexer/i, '注意力', '序列分片、有效注意力范围与掩码'],
        TP: [/matmul|gemm/i, '矩阵分片', '矩阵分片形状与计算效率'],
        DP: [null, '数据副本', '样本数、有效 token 和数据准备'],
        PP: [null, '流水段', '各段层数、重算和流水气泡'],
        EP: [null, '专家计算', '专家路由 token、填充和专家分配']
    };
    const [match, label, advice] = rules[domain];
    if (match) {
        const parts = windows.map(window => balanceWindow(window.events,window.start,window.end,match));
        const names = parts.map(part => part?.events.map(event => event.name).join('|'));
        if (!parts.every(Boolean) || new Set(names).size !== 1) {
            return {windows, label:`${label}序列未对齐，仅比较整窗`, advice, specific:false};
        }
        windows = parts.map((part,index) => ({...part,call:windows[index].call}));
        for (const window of windows) {
            const shapes = window.events.map(event => shapeKey(recordFor(event)?.['Input Shapes']) || shapeKey(event.input_shapes));
            if (shapes.every(Boolean)) window.volume = {value:shapes[0].split(';')[0].slice(0,60),label:`${label}首核输入形状`};
        }
    }
    const specific = domain === 'EP' ? windows.every(window => window.volume) :
        domain === 'DP' ? windows.every(window => window.phase) : true;
    return {windows, label:specific ? label : `${label}未证实，仅比较整窗`, advice, specific};
}

function expertVolume(previous, events) {
    const tokens = previous.routed_tokens ?? previous.args?.routed_tokens;
    if (Number.isSafeInteger(tokens) && tokens >= 0) return {value:tokens, label:'路由 token'};
    const matrices = events.filter(event => /matmul/i.test(event.name));
    if (!matrices.length || matrices.length % 2 || !events.some(event => /silu|swish|gelu/i.test(event.name))) return null;
    const shapes = matrices.map(event => shapeKey(recordFor(event)?.['Input Shapes']) || shapeKey(event.input_shapes));
    let rows = 0;
    for (let index = 0; index < shapes.length; index += 2) {
        const first = /^(\d+),(\d+);\d+,\d+;*$/.exec(shapes[index]);
        const second = /^(\d+),(\d+);\d+,\d+;*$/.exec(shapes[index+1]);
        if (!first || !second || first[1] !== second[1] || first[2] === second[2]) return null;
        rows += Number(first[1]);
    }
    return {value:rows, label:'成对矩阵首投影输入行数（代理量，非路由实测）'};
}

function indexBalance(chains, add) {
    const calls = new Map(), phases = new Map(), previous = new Map(), streams = new Map(), replicas = new Map();
    const threshold = 50;
    const comparableDomains = new Set();
    let skipped = 0, incomplete = 0;
    function append(map, key, item) {
        if (!map.has(key)) map.set(key, []);
        map.get(key).push(item);
    }
    function signature(event) {
        return JSON.stringify([String(event.step), String(event.group_id), event.name, event.collective_id ?? null]);
    }
    function complete(group, rows) {
        const ranks = new Set(rows.map(row => Number(row.rank)));
        return group && group.complete !== false && !group.missing_ranks?.length && !group.unexpected_ranks?.length &&
            rows.every(row => /^\d+$/.test(String(row.rank))) && group.members?.every(rank => /^\d+$/.test(String(rank))) &&
            rows.length >= 2 && ranks.size === rows.length && group.members?.length === ranks.size &&
            new Set(group.members.map(Number)).size === ranks.size && group.members.every(rank => ranks.has(Number(rank)));
    }
    function spread(values) {
        return Math.max(...values) - Math.min(...values);
    }
    function waitText(event) {
        const detail = operatorDetails.communication?.[String(event.event_id)];
        const wait = detail?.time?.['Wait Time(ms)'];
        return detail?.status === 'matched' && wait != null && String(wait).trim() && Number.isFinite(Number(wait)) && Number(wait) >= 0
            ? `本卡通信等待 ${(Number(wait)*1000).toFixed(1)} μs` : '本卡通信等待未证实';
    }
    function compare(raw, domain, group, label) {
        if (raw.some(window => !window)) { incomplete++; return; }
        const analysis = balanceEvidence(domain, raw);
        const windows = analysis.windows;
        comparableDomains.add(domain);
        const gap = spread(windows.map(window => window.busy));
        if (gap < threshold) return;
        const volumeType = windows[0].volume?.label;
        const comparable = volumeType && windows.every(window => window.volume?.label === volumeType);
        const evidence = windows.map(window => {
            const stage = domain === 'PP' ? `Stage ${knownStage(window.first.rank)} ` : '';
            return `${stage}R${window.first.rank} ${window.busy.toFixed(1)} μs（${window.events.length} 核${comparable ? '，'+window.volume.value : ''}）`;
        }).join('、');
        let volume = comparable ? `各卡括号内第二项为${volumeType}。` : '';
        if (domain === 'EP' && (!comparable || volumeType !== '路由 token')) volume += '专家路由量未证实。';
        else if (!comparable || /形状/.test(volumeType)) volume += '业务量未证实。';
        const ratio = gap / Math.max(...windows.map(item => item.busy));
        const comparison = `${domain}|${group}|${windows[0].first.step}|${windows[0].first._start}`;
        for (const window of windows) {
            const waiting = window.call ? waitText(window.call) : '未关联同一 micro 的通信等待';
            add('M2', window.first, window.last,
                `${label}，${analysis.label}，计算忙时差 ${gap.toFixed(1)} μs（较长一端的 ${(ratio*100).toFixed(1)}%）。${evidence}。${volume}${waiting}。`, domain,
                {group, metric:'compute', comparison, impact:gap, strong:analysis.specific && ratio >= 0.1,
                    pattern:analysis.label + (window.phase || ''), advice:`核对${analysis.advice}。`,
                    conclusion:'计算耗时不均候选；负载归因未证实，需核对实际工作量和执行效率。'});
        }
    }
    for (const event of data.events) {
        if (event.kind !== 'communication' || event.group_id == null || !event.name || event.step == null) continue;
        append(calls, signature(event), event);
        append(streams, JSON.stringify([String(event.step), String(event.group_id), Number(event.rank)]), event);
    }
    for (const stream of streams.values()) {
        stream.sort((first, second) => first._start - second._start);
        for (let index = 1; index < stream.length; index++) previous.set(stream[index], stream[index-1]);
    }
    for (const rows of calls.values()) {
        const group = groupMap.get(String(rows[0].group_id));
        const domains = [...new Set(eventDomains(rows[0]))].filter(domain => /^(DP|TP|CP|EP|PP)$/.test(domain));
        if (!domains.length) continue;
        if (!complete(group, rows) || rows.some(event => !Number.isFinite(event._start) || !(event._end > event._start))) {
            skipped++; continue;
        }
        const gap = spread(rows.map(event => event._start));
        const prior = rows.map(event => previous.get(event));
        const aligned = prior.every(event => event && signature(event) === signature(prior[0])) && complete(group, calls.get(signature(prior[0])));
        for (const domain of domains) {
            if (!rows.every(event => eventDomains(event).includes(domain))) { skipped++; continue; }
            if (gap >= threshold) for (const event of rows) {
                add('M2', event, event, `同组通信开始相差 ${gap.toFixed(1)} μs。${waitText(event)}。`, domain,
                    {group:group.group_id, metric:'arrival', comparison:signature(event), impact:gap, strong:false,
                        pattern:event.name.split('__')[0], conclusion:'通信到达差不等于计算负载不均；需核对时钟和同步关系。'});
            }
            if (domain === 'PP') continue;
            const stages = new Set(rows.map(event => knownStage(event.rank)));
            if (!aligned || stages.size !== 1 || stages.has(null)) { incomplete++; continue; }
            const windows = rows.map((event, index) => {
                const before = prior[index];
                const window = balanceWindow(chains.get(event.step+'|'+event.rank), before._end, event._start);
                if (!window) return null;
                window.call = event;
                if (domain === 'EP' && /alltoall/i.test(before.name) && /alltoall/i.test(event.name)) {
                    window.volume = expertVolume(before, window.events);
                }
                return window;
            });
            compare(windows, domain, group.group_id, '同组相邻两次通信之间');
        }
    }
    for (const group of groupMap.values()) {
        if (canonicalDomain(group.domain || group.kind) !== 'DP') continue;
        for (const rank of group.members || []) append(replicas, Number(rank), group);
    }
    for (const region of data.compute_regions || []) {
        if (!['f','b'].includes(region.phase) || !/^\d+$/.test(String(region.micro)) || region.step == null || region.group_id == null) continue;
        append(phases, JSON.stringify([String(region.step), String(region.group_id), region.phase, String(region.micro)]), region);
        for (const group of replicas.get(Number(region.rank)) || []) {
            append(phases, JSON.stringify(['DP',String(region.step),String(group.group_id),region.phase,String(region.micro)]),
                {...region,replica:group});
        }
    }
    for (const rows of phases.values()) {
        const first = rows[0], group = first.replica || groupMap.get(String(first.group_id));
        const domain = first.replica ? 'DP' : 'PP';
        if (!group || canonicalDomain(group.domain || group.kind) !== domain) continue;
        const stages = rows.map(region => knownStage(region.rank));
        if (!complete(group, rows) || stages.includes(null) || new Set(stages).size !== (first.replica ? 1 : rows.length) ||
            rows.some((region,index) => region.stage != null && Number(region.stage) !== stages[index])) { skipped++; continue; }
        const windows = rows.map(region => region.start_us == null || region.end_us == null ? null : balanceWindow(chains.get(region.step+'|'+region.rank),
            Number(region.start_us), Number(region.end_us)));
        for (const [index,window] of windows.entries()) {
            if (!window) continue;
            window.phase = first.phase;
            const count = rows[index].valid_tokens ?? rows[index].sample_count;
            if (first.replica && Number.isSafeInteger(count) && count >= 0) {
                window.volume = {value:count,label:rows[index].valid_tokens != null ? '有效 token' : '样本数'};
            }
        }
        compare(windows, domain, group.group_id, `micro ${first.micro} ${first.phase === 'f' ? '前向' : '反向'}`);
    }
    const absent = ['PP','EP','DP','CP','TP'].filter(domain => !comparableDomains.has(domain));
    issueNotes.set('M2', `组员或调用不匹配 ${skipped} 组，计算窗口未证实 ${incomplete} 组。` +
        (absent.length ? `无可比计算窗口：${absent.join('、')}。` : ''));
}
