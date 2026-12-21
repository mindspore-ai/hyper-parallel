function findCaseIntervals(id) {
    const indexedCases = {
        'SC-2':[['S1','S2'],'同一流上的连续短算子链，需结合依赖关系判断能否融合。'],
        'M1':[['M1'],'同阶段多卡出现同名同形状计算，需核实输入是否重复、能否按维度切分。'],
        'M2':[['M2'],'同组各卡的计算忙时或通信到达时间存在差异，需对齐微批与工作量。'],
        'M3':[['M3'],'未掩盖通信达到 20 μs，需核实相邻计算与通信能否并行。'],
    };
    if (indexedCases[id]) {
        const [directions,rule] = indexedCases[id];
        return {boxes:directions.flatMap(key => issueIndex.get(key)),rule};
    }
    const free = id === 'SC-1';
    const rule = free ? '步内 Free ≥ 100 μs，不含整步首尾。' : '单次计算耗时 ≥ 100 μs，需结合输入规模判断。';
    const boxes = [];
    for (const event of data.events) {
        if (event.kind !== (free ? 'free' : 'compute') || !(event._duration >= 100)) continue;
        const step = data.steps[event.step];
        if (free && !(event._start > Number(step?.start_us) && event._end < Number(step?.end_us))) continue;
        boxes.push({step:String(event.step),rank:Number(event.rank),kind:event.kind,events:[event]});
    }
    return {boxes,rule};
}

function drawCaseWindow(figure, shot, names, side, title) {
    const {start, end, tracks, marks} = shot;
    const wrapper = element('div', 'case-tracks');
    const canvas = element('canvas', 'case-timeline');
    canvas.setAttribute('role','img');
    canvas.setAttribute('aria-label', `${title} ${side} 组时间轴 · Rank ${[...new Set(tracks.map(track => track.rank))].join('、')}`);
    wrapper.append(canvas);
    figure.append(wrapper);
    const width = 1220, height = 46 + tracks.length*36, left = 133, plot = width-left-14;
    const coordinate = time => left + (time-start)/(end-start)*plot;
    const ctx = canvas.getContext('2d');
    canvas.width = width*2;
    canvas.height = height*2;
    ctx.scale(2,2);
    ctx.font = '14px system-ui';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#52677a';
    ctx.fillText('时间（μs）',12,19);
    for (let tick=0; tick<=7; tick++) {
        const time = start + (end-start)*tick/7;
        ctx.textAlign = tick === 7 ? 'right' : tick ? 'center' : 'left';
        ctx.fillText(time.toFixed(2),coordinate(time),19);
    }
    ctx.textAlign = 'left';
    tracks.forEach(({rank,kind,events},index) => {
        const top = 37 + index*36;
        ctx.fillStyle = index%2 ? '#f1f6fa' : '#f8fafb';
        ctx.fillRect(0,top,width,35);
        ctx.fillStyle = '#28485e';
        ctx.fillText(`Rank ${rank}`,12,top+17);
        ctx.fillText(kindNames[kind],82,top+17);
        const buckets = new Map();
        for (const [offset,duration,nameId,domain] of events) {
            const begin = Math.max(left,coordinate(start+offset/1000));
            const finish = Math.min(left+plot,coordinate(start+(offset+duration)/1000));
            const name = names[nameId], span = finish-begin;
            const fill = domain?.startsWith('#') ? domain : domainColors[domain] || color(name);
            if (span < 2) {
                const pixel = Math.floor((begin+finish)/2);
                if (!buckets.has(pixel)) buckets.set(pixel,new Map());
                const counts = buckets.get(pixel);
                counts.set(fill,(counts.get(fill)||0)+1);
                continue;
            }
            ctx.fillStyle = fill;
            ctx.fillRect(begin,top+7,span,21);
            const label = fitLabel(name,span-6,ctx.font);
            if (label) {
                ctx.fillStyle = 'white';
                ctx.fillText(label,begin+3,top+17);
            }
        }
        for (const [pixel,counts] of buckets) {
            ctx.fillStyle = [...counts].sort((first,second) => second[1]-first[1])[0][0];
            ctx.fillRect(pixel,top+7,1.2,21);
        }
        for (const mark of marks.filter(mark => mark.rank === rank && mark.kind === kind)) {
            const begin = coordinate(mark.start), span = Math.max(2,coordinate(mark.end)-begin);
            ctx.fillStyle = side === 'A' ? '#f12d4918' : '#0873670c';
            ctx.strokeStyle = side === 'A' ? '#be2440' : '#428995';
            ctx.lineWidth = 2;
            ctx.fillRect(begin,top+3,span,29);
            ctx.strokeRect(begin,top+3,span,29);
        }
    });
}

function initializeCaseSearch() {
    const panel = q('case-panel'), info = panel.querySelector('.course-info');
    const {topics,cases,names,windows} = consumeJSON('case-windows');
    const dialog = document.getElementById('case-dialog'), study = dialog.querySelector('#case-study');
    const picker = dialog.querySelector('#case-picker');
    q('directions').before(panel);
    panel.hidden = false;
    dialog.querySelector('header button').onclick = () => dialog.close();
    dialog.addEventListener('click', event => {
        if (event.target !== dialog) return;
        const bounds = dialog.getBoundingClientRect();
        if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
    });
    const expanded = new Set();
    function showStudy(id) {
        const [title, problem, location, solution, analysis] = cases[id];
        const item = studies[id], single = id.startsWith('SC-');
        study.replaceChildren(document.getElementById('case-template').content.cloneNode(true));
        study.querySelector('#sample-title').textContent = `2、问题区间样例 · ${single ? title.split(' · ')[1] : item.sample}`;
        study.querySelector('.problem-location').textContent = location;
        study.querySelectorAll('dd').forEach((cell,index) => cell.textContent = [analysis,problem,solution][index]);
        if (single) study.querySelectorAll('.before,.after').forEach(section => section.classList.add('single-study'));
        drawDiagram(study.querySelector('.before'),item.before,item.caption);
        drawDiagram(study.querySelector('.after'),item.after,item.result);
        const toggle = study.querySelector('#case-toggle'), content = study.querySelector('#sample-content');
        function expand(open) {
            if (open && !content.querySelector('canvas')) {
                content.querySelectorAll('figure').forEach((figure,index) => {
                    const side = index ? 'B' : 'A', frames = windows[`${side}-${id}`];
                    const ranks = [...new Set(frames.flatMap(frame => frame.marks.map(mark => mark.rank)))];
                    const caption = id === 'PP-8' ? 'PP8 · 1F1B' : `Step ${frames[0].marks[0].step} · Rank ${ranks.join('、')}`;
                    const source = ['DP-1','CP-2'].includes(id) ? '教学示意 · 非实测时长' : index ? '按原图重绘 · 色块边界近似' : '示例采集';
                    const spans = frames.map(frame => (Math.max(...frame.marks.map(mark=>mark.end))-Math.min(...frame.marks.map(mark=>mark.start))).toFixed(3));
                    const detail = id === 'EP-1' ? '首个 MatMul 对齐 · ' : id === 'PP-1' ? '同一刻度 · Send '+((frames[0].marks[0].end-frames[0].marks[0].start)/1000).toFixed(2)+' ms · ' : '';
                    figure.querySelector('span').textContent = `${caption} · ${source} · ${detail}框选跨度 ${spans.join(' / ')} μs`;
                    for (const frame of frames) drawCaseWindow(figure,frame,names,side,title);
                });
            }
            content.hidden = !open;
            toggle.setAttribute('aria-expanded',String(open));
            toggle.querySelector('span').textContent = open ? '收起样例' : '展开样例';
            if (open) expanded.add(id); else expanded.delete(id);
        }
        toggle.onclick = () => expand(content.hidden);
        expand(expanded.has(id));
        dialog.scrollTop = 0;
    }
    let selected, lastScene;
    function refresh() {
        if (!selected || scene === lastScene) return;
        lastScene = scene;
        const count = filteredIssueLanes(selected.boxes).length;
        info.replaceChildren(element('strong','',count ? `当前筛选下 ${count} 处候选` : '当前筛选下未命中'),selected.rule);
    }
    function clear() {
        selected = lastScene = null;
        info.replaceChildren();
        for (const item of panel.querySelectorAll('[data-case]')) item.setAttribute('aria-pressed','false');
    }
    function addTopics(selector, groups) {
        const list = panel.querySelector(selector);
        for (const [key, label, ids] of groups) {
            const button = element('button','',label);
            button.type = 'button';
            button.dataset.case = key;
            button.setAttribute('aria-pressed','false');
            button.onclick = () => {
                clear();
                indexIssues();
                button.setAttribute('aria-pressed','true');
                selected = findCaseIntervals(key);
                refresh();
            };
            const explain = element('button','case-open','案例讲解');
            explain.type = 'button';
            explain.dataset.explain = key;
            explain.title = label + ' · 案例讲解';
            explain.setAttribute('aria-haspopup','dialog');
            explain.setAttribute('aria-controls','case-dialog');
            explain.onclick = () => {
                dialog.querySelector('#case-title').textContent = label;
                picker.hidden = ids.length === 1;
                picker.replaceChildren(...ids.map(id => new Option(id+' · '+cases[id][0],id)));
                showStudy(ids[0]);
                dialog.showModal();
            };
            list.append(button,explain);
        }
    }
    picker.onchange = () => showStudy(picker.value);
    addTopics('.course-single',topics.single);
    addTopics('.course-multi',topics.multi);
    return {refresh,clear};
}
