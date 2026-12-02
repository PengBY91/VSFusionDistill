"use strict";
// Legacy summaries deliberately do not enter the current actual-raw result table.
function historicalTable(headers,rows){return `<div class="table-wrap"><table><thead><tr>${headers.map(h=>`<th>${e(h)}</th>`).join("")}</tr></thead><tbody>${rows.join("")||`<tr><td colspan="${headers.length}">无匹配结果</td></tr>`}</tbody></table></div>`;}
function historicalRow(cells){return `<tr>${cells.map(c=>`<td>${c}</td>`).join("")}</tr>`;}
function legacyArtifact(a){
    const metrics=[...new Set(a.rows.flatMap(r=>Object.keys(r.metrics)))];
    const rows=a.rows.map(r=>historicalRow([e(r.branch),e(r.level),e(r.gt),...metrics.map(k=>pct(r.metrics[k]))]));
    return `<details class="legacy-artifact"><summary><strong>${e(a.label)}</strong><span>${e(a.host)} · ${e(a.split)} · ${num(a.rows.length)} 项</span></summary><div class="notice info">划分标签来自目录名；权重：${e(a.weight)}。run 级产物未确认对应哪一次启动，不按它补写训练完成状态。</div>${historicalTable(["分支","level","GT",...metrics],rows)}<div class="path-line">来源：${e(a.path)}<br>SHA256：${e(a.sha256)}${(a.mirrors||[]).map(p=>`<br>镜像：${e(p)}`).join("")}</div><details class="raw-detail"><summary>查看原始结果 JSON</summary><pre>${e(JSON.stringify(a.original,null,2))}</pre></details></details>`;
}
function legacyValidationPanel(d){return `${stateNotice(d)}<h3>旧运行已有评测</h3><p class="result-note">这些是旧工具读取的 run 级结果，保留原 level、分支、GT 与召回指标名称。raw/EMA 身份未核实，与本轮 actual raw val 分开。</p>${(d.legacy_results||[]).map(legacyArtifact).join("")||empty("该运行尚未找到评测文件","仍可在「旧工具实验结果」查看已整理的汇总表和独立归档。")}`;}
function correctedArmNote(note){return String(note||"").replace("（最接近文献帧级口径）","（同录音留出诊断）");}
function legacyCatalogPanel(c){
    if(c.error)return empty("旧工具结果读取失败",c.error);
    const q=S.query.toLowerCase(),matches=v=>!q||JSON.stringify(v).toLowerCase().includes(q);
    const arms=c.curated?.arms,teachers=c.curated?.teachers,t=teachers?.original||{};
    const armRows=(arms?.original?.arms||[]).filter(matches).map(a=>{
        const split=/val-ID/i.test(a.note)?"val_id":/train 自评/.test(a.note)?"train 自评":"val（旧表记录）";
        const seed=/三\s*seed/.test(a.note)?"3 seed 汇总":/两\s*seed/.test(a.note)?"2 seed 汇总":"未记录";
        return historicalRow([e(a.arm),e(a.branch),e(split),e(seed),pct(a.ap),pct(a.ap50),pct(a.ar),e(correctedArmNote(a.note))]);
    });
    const teacherRows=(t.rows||[]).flatMap(r=>Object.entries(r.cells).map(([branch,m])=>{
        const model=t.models.find(v=>v.key===r.model),subset=t.subsets.find(v=>v.key===r.subset);
        const label=branch==="sonar_blob"?"sonar · blob":`${branch} · all（旧表命名）`;
        const record={model,subset,branch,m};
        return matches(record)?historicalRow([e(model?.label||r.model),e(subset?.label||r.subset),e(label),num(m.n),pct(m.AP),pct(m.AP50)]):null;
    })).filter(Boolean);
    const artifacts=(c.artifacts||[]).filter(matches);
    return `<div class="notice info">已恢复旧工具保存的实验汇总和评测归档。汇总表属于历史整理记录；各评测文件单独列出来源。val_id 仅为训练录音内留出诊断，不能当作文献协议；本页没有统一重验 raw/EMA 或重新评价。</div><div class="stat-grid">${stat("旧实验汇总",num(arms?.original?.arms?.length),`更新 ${arms?.original?.updated||"未记录"}`)}${stat("教师对比",num((t.rows||[]).reduce((n,r)=>n+Object.keys(r.cells).length,0)),"2 个教师 · 3 个子集 · 3 个分支 / GT 范围")}${stat("评测文件",num(c.artifacts?.length),"按来源保留，不等于独立实验次数")}${stat("指标行",num((c.artifacts||[]).reduce((n,a)=>n+a.rows.length,0)),"level / 分支 / GT 分列")}</div><h3>旧实验汇总 · B0 / Bcam / B2</h3><p class="result-note">多 seed 均值与单次评测分开。旧汇总未记明 GT 范围、raw/EMA 和 AR 的 maxDets；AR 保留原名。</p>${historicalTable(["实验","分支","划分","种子汇总","mAP@[.5:.95]","AP50","AR（口径未记）","历史备注"],armRows)}<div class="path-line">来源：${e(arms?.source)}<br>旧表来源说明：${e(arms?.original?.source)}</div><h3 class="legacy-section-title">旧教师对比</h3><p class="result-note">${e(t.note)} 以下复现旧表数值与子集成员说明，不据此认定与当前教师实验可比。seed 与 raw/EMA 在此表未记明。</p><div class="recipe-grid">${(t.models||[]).map(m=>`<section class="recipe-box"><h3>${e(m.label)}</h3><p>${e(m.detail)}</p></section>`).join("")}</div><p class="result-note">全部 val：900 帧 / 10 录音；共同未训练 8 条：720 帧（旧表记录）；旧教师训练覆盖 2 条：180 帧。sonar blob 为对应子集。</p>${historicalTable(["教师","子集","分支 / GT 范围","帧数","mAP@[.5:.95]","AP50"],teacherRows)}<div class="path-line">来源：${e(teachers?.source)}</div><h3 class="legacy-section-title">评测归档 · ${artifacts.length} / ${c.artifacts?.length||0} 文件</h3><p class="result-note">使用左侧搜索框筛选实验名、val_id、train、主机或路径；展开一项查看完整指标和原始 JSON。未知划分保持未记录。</p>${artifacts.map(legacyArtifact).join("")}`;
}
function renderLegacyCatalog(){
    document.querySelector('.tabs').hidden=true;
    $("detail-heading").innerHTML='<div><h2>旧工具实验结果</h2><p>已整理的实验表、教师对比与已有评测文件</p></div>';
    $("detail-content").innerHTML=S.catalog?legacyCatalogPanel(S.catalog):empty("正在读取旧工具结果","载入已保存的历史表和评测 JSON。");
}
async function loadLegacyCatalog(){
    try{if(!S.catalog){S.catalog=await get('/api/legacy-results');if(S.id==='legacy-results')renderLegacyCatalog();}}
    catch(error){if(S.id==='legacy-results')$("detail-content").innerHTML=empty("暂时无法读取旧工具结果",error.message);}
}
