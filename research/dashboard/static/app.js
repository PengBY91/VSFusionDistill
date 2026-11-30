"use strict";
const $=id=>document.getElementById(id);
const SONAR_2655_RUNS=["sonar_2655_t","sonar_2655_c","sonar_2655_a","sonar_2655_b"];
const LINKED_RUNS=["comparisons","legacy-results",...SONAR_2655_RUNS,"cmold_topk_b","cmold_topk_a","recording_half_a","recording_half_b","recording_resume_a","recording_resume_b","recording_a","recording_b","recording_teacher","camera_teacher","sonar_student","camera_s","camera_l","kd_clear","kd_blur"];
const canLink=id=>LINKED_RUNS.includes(id)||/^history:[\w:./-]+$/.test(id);
function route(){
    const raw=location.hash.slice(1);
    const panel=raw.endsWith("/validation")?"validation":"monitor";
    const key=panel==="validation"?raw.slice(0,-11):raw;
    try{return [decodeURIComponent(key),panel];}catch{return ["","monitor"];}
}
const [linkedRun,linkedPanel]=route();
const S={overview:null,detail:null,id:canLink(linkedRun)?linkedRun:SONAR_2655_RUNS[0],panel:linkedPanel==="validation"?"validation":"monitor",paused:false,busy:false,seq:0,epoch:"latest",logScale:false,follow:true,configOpen:false,range:"recent",query:"",error:null,lastSync:null};
let showAllHistory=false;
const STATUS={training:"训练中",queued:"排队中",blocked:"等待前序故障处理",starting:"正在初始化",preflight:"GPU 预检",connecting:"连接中",completed:"已完成",stopped:"已停止",failed:"运行失败",offline:"连接中断",stale:"日志暂未更新",attention:"数值异常",archived:"旧运行 · 状态未核实",unknown:"状态未知"};
const CLASS={"100lbs_aircraft_bomb":"炸弹 · bomb","mortar_shell":"迫击炮弹 · mortar","incindiary_grenade":"燃烧弹 · grenade"};
const e=v=>String(v??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const num=(v,d=0)=>typeof v==="number"&&Number.isFinite(v)?v.toLocaleString("en-US",{maximumFractionDigits:d,minimumFractionDigits:d}):"—";
const pct=v=>typeof v==="number"&&v>=0?`${num(v*100,2)}%`:"—";
const time=v=>v?new Date(v*1000).toLocaleTimeString("zh-CN",{hour12:false}):"—";
function duration(v){if(v==null||!Number.isFinite(v))return "—";if(v<60)return `${Math.floor(v)} 秒`;if(v<3600)return `${Math.floor(v/60)} 分`;return `${Math.floor(v/3600)} 小时 ${Math.floor(v%3600/60)} 分`;}
function age(v){return v==null?"无记录":`${duration(v)}前`;}
function freshState(r){if(!r)return "connecting";if(r.scope==="current"&&r.observed_at&&(Date.now()/1000-r.observed_at>75)&&["training","starting","stale","attention"].includes(r.state))return "offline";return r.state||"unknown";}
function badge(r){const state=freshState(r);const label=r.camera_teacher_baseline?"可用基线":STATUS[state]||state;return `<span class="badge ${e(state)}"><i class="status-dot"></i>${e(label)}</span>`;}
function friendly(r){if(r.scope==="current")return r.title;const name=r.title||"";if(name==="weak_coverage_sonar_s_student")return "单声呐 S · 上一版 (4,138 train)";if(name.includes("weak_coverage_camera"))return "相机 M · 本地迁出尝试";if(name.includes("camera_recording_m"))return "相机 M · 早期划分";if(name.includes("camera_recording_baseline"))return "相机 S · 早期划分";if(name.includes("scene_camera_m_pilot"))return "相机 M · pilot";if(name.includes("scene_camera_m"))return `相机 M · 场景划分${name.includes("after_pilot")?" · 复核后":" · 原尝试"}`;if(name.includes("scene_sonar_s"))return `声呐 S · 场景划分${name.includes("after_pilot")?" · 复核后":" · 原尝试"}`;return name;}
async function get(url){const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),10000);try{const response=await fetch(url,{cache:"no-store",signal:controller.signal});const value=await response.json();if(!response.ok)throw new Error(value.error||`HTTP ${response.status}`);return value;}finally{clearTimeout(timer);}}
function syncLabel(){const paused=S.paused?"已暂停 · ":"";$("sync-status").textContent=S.lastSync?`${paused}更新于 ${time(S.lastSync)}`:`${paused}连接中`;$("pause").textContent=S.paused?"继续刷新":"暂停刷新";$("pause").title=S.paused?"继续自动刷新":"暂停自动刷新";$("network-error").hidden=!S.error;$("network-error").textContent=S.error?`暂时无法更新，保留上次读取内容。${S.error}`:"";}
function dateKey(value){if(value==null)return "时间未记录";const parts=new Intl.DateTimeFormat("en-CA",{timeZone:"Asia/Shanghai",year:"numeric",month:"2-digit",day:"2-digit"}).formatToParts(new Date(value*1000));const part=key=>parts.find(p=>p.type===key).value;return `${part("year")}-${part("month")}-${part("day")}`;}
function clock(value){return value==null?"未记录":new Date(value*1000).toLocaleTimeString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false,hour:"2-digit",minute:"2-digit",second:"2-digit"});}
function runStamp(r){const t=r.timing||{};return t.started_at==null?"开始时间未记录":`${dateKey(t.started_at)} ${clock(t.started_at)}`;}
function recordLabel(r){return r.history_number!=null?`记录 #${r.history_number}`:"历史记录";}
function displayedRuns(overview){
    const registered=overview.current||[];
    const active=registered.filter(r=>!["completed","stopped","failed","archived"].includes(freshState(r)));
    const finished=registered.filter(r=>!active.includes(r)).map(r=>({...r,scope:"history"}));
    const archived=[...finished,...(overview.history||[])].sort((a,b)=>
        (b.timing?.started_at??0)-(a.timing?.started_at??0)||a.title.localeCompare(b.title,"zh-CN"));
    return {active,archived};
}
function renderNav(){
    if(!S.overview)return;
    $("legacy-results-nav").classList.toggle("selected",S.id==="legacy-results");
    const comparisons=$("comparisons-nav");
    comparisons.classList.toggle("selected",S.id==="comparisons");
    if(S.id==="comparisons")comparisons.setAttribute("aria-current","page");
    else comparisons.removeAttribute("aria-current");
    const {active:current,archived:history}=displayedRuns(S.overview),query=S.query.toLowerCase();
    const matches=r=>`${r.title} ${r.id} ${STATUS[freshState(r)]||""} ${r.experiment_name||""} ${friendly(r)} ${r.configuration?.model||""} ${r.host} ${runStamp(r)} ${recordLabel(r)}`.toLowerCase().includes(query);
    const row=r=>`<button class="nav-run ${r.id===S.id?"selected":""}" data-id="${e(r.id)}" title="${e(r.title)} · ${e(runStamp(r))}" aria-label="查看${r.scope==="history"?e(recordLabel(r))+" · ":""}${e(friendly(r))}" ${r.id===S.id?'aria-current="true"':""}><i class="status-dot" style="color:${["training","completed"].includes(freshState(r))?"#7ac9a6":"#a6b5b0"}"></i><span>${r.scope==="history"?`<small class="history-stamp">${e(recordLabel(r))} · ${clock(r.timing?.started_at)}</small>`:""}<strong>${e(friendly(r))}</strong><small>${r.scope==="current"?e(r.configuration?.model||r.host):`${r.configuration?.legacy?e(r.host)+" · ":""}${r.legacy_result_count?`${r.legacy_result_count} 份评测 · `:""}${STATUS[freshState(r)]||"未知"} · ${r.configuration?.train_images!=null?num(r.configuration.train_images)+" train":"epoch "+num(r.progress?.epoch)+" / "+num(r.configuration?.epochs)}`}</small></span></button>`;
    $("run-count").textContent=current.length+history.length;$("history-count").textContent=history.length;
    $("current-nav").innerHTML=current.filter(matches).map(row).join("")||'<p class="nav-empty">无匹配记录</p>';
    let previousDay=null;
    const matching=history.filter(matches);
    const visible=query||showAllHistory?matching:matching.filter((r,i)=>i<16||r.id===S.id);
    $("history-nav").innerHTML=visible.map(r=>{const day=dateKey(r.timing?.started_at),group=day!==previousDay?`<div class="history-date">${e(day)}</div>`:"";previousDay=day;return group+row(r);}).join("")||'<p class="nav-empty">无匹配记录</p>';
    const toggle=$("history-toggle");
    toggle.hidden=Boolean(query)||matching.length<=16;
    toggle.textContent=showAllHistory?"仅显示最近记录":`查看全部 ${matching.length} 条`;
    if(query)document.querySelector(".history").open=true;
}
function card(r){
    const p=r.progress||{},cfg=r.configuration||{},latest=r.latest_val;
    const frozen=freshState(r)!=="training",gpu=r.gpu,baseline=r.camera_teacher_baseline||r.sonar_baseline;
    const is2655=SONAR_2655_RUNS.includes(r.id);
    let type="CAMERA · BASELINE";
    if(r.id==="sonar_2655_t")type="SONAR · TEACHER";
    else if(r.id==="sonar_2655_b")type="SONAR → SONAR KD";
    else if(r.id==="sonar_2655_c"||r.id.startsWith("kd_")||cfg.distillation)type="CAMERA → SONAR KD";
    else if(r.id==="sonar_student"||cfg.modality==="sonar")type="SONAR · STUDENT";
    else if(r.id==="camera_teacher")type="CAMERA · TEACHER";
    const endsAt=!frozen&&is2655&&r.observed_at&&Number.isFinite(p.eta_seconds)?clock(r.observed_at+p.eta_seconds).slice(0,5):null;
    const estimate=endsAt?`预计结束 <b>${e(endsAt)}</b>`:`剩余估计 <b>${frozen?"—":duration(p.eta_seconds)}</b>`;
    const valLabel=is2655?"Val885 mAP":"最新 val mAP";
    return `<article class="run-card ${r.id===S.id?"selected":""}" data-id="${e(r.id)}" tabindex="0" role="button" aria-label="查看${e(r.title)}详情"><div class="card-top"><div><div class="run-type">${type}</div><h2>${e(r.title)} <span class="metric-label">${e(cfg.model||"")}</span></h2><div class="run-host">${e(r.host)}</div></div>${badge(r)}</div><div class="card-progress"><strong>${num(p.percent,1)}</strong><span class="percent">%</span><span class="epoch">epoch ${num(p.epoch)} <span>/ ${num(p.epochs)}</span></span></div><div class="progress-track"><i style="width:${Math.max(0,Math.min(100,p.percent||0))}%"></i></div><div class="card-info">${baseline?`<span>Val445 mAP <b>${pct(baseline.val445.pooled.mAP)}</b></span><span class="right">Test608 mAP <b>${pct(baseline.test608.pooled.mAP)}</b></span>`:`<span>${estimate}</span><span class="right">${valLabel} <b>${latest?pct(latest.metrics?.pooled?.mAP):"等待验证"}</b></span>`}<span>${gpu?e(gpu.name.replace("NVIDIA GeForce ","")):"设备信息采集中"}</span><span class="right">${gpu?`整卡 ${num(gpu.util)}% · ${num(gpu.used_mib/1024,1)} GB`:""}</span></div><div class="card-bottom"><span>采集 ${r.observed_at?time(r.observed_at):"等待连接"}</span><span class="${frozen&&r.state!=="completed"?"freshness-old":""}">${r.log_age!=null?`日志 ${age(r.log_age)}`:e(r.error||"正在读取训练记录")}</span></div></article>`;
}
function queuedCard(r){
    const cfg=r.configuration||{};
    const note=r.state==="queued"?"已通过 GPU 预检，等 CMOLD 组完成后在同卡运行。":"前序 CMOLD 运行失败，等待处理。";
    return `<article class="run-card ${r.id===S.id?"selected":""}" data-id="${e(r.id)}" tabindex="0" role="button" aria-label="查看${e(r.title)}详情"><div class="card-top"><div><h2>${e(r.title)}</h2><div class="run-host">${e(cfg.model)} · ${e(r.host)}</div></div>${badge(r)}</div><p class="result-note">${e(note)}</p><div class="card-bottom"><span>${num(cfg.epochs)} 轮 · ${num(r.progress?.total)} 步</span><span>Val${num(cfg.val_images)}</span></div></article>`;
}
function renderCards(){
    if(!S.overview)return;
    renderCombinationOverview(S.overview.sonar_2655_combinations);
    const {active}=displayedRuns(S.overview);
    $("current-cards").innerHTML=active.map(r=>["queued","blocked"].includes(r.state)?queuedCard(r):card(r)).join("")||'<div class="empty-panel">当前没有运行或排队任务。<button type="button" class="outline-button comparison-link" data-id="comparisons">查看实验对比</button></div>';
}

const COMBINATION_NAMES={
    a:"A · 纯声呐",b:"B · 普通声呐 KD",c:"C · CMOLD",
    "a-flip":"A＋镜像","b-flip":"B＋镜像","c-flip":"C＋镜像",
    "c-views":"C＋相机多视图","c-views-flip":"C＋相机多视图＋镜像",
    f:"F · 融合教师 KD","f-views":"F＋相机多视图","f-flip":"F＋镜像","f-views-flip":"F＋相机多视图＋镜像"
};
const COMBINATION_STATUS={...STATUS,ready:"预检通过",preparing:"正在初始化",failed_preflight:"预检失败",
    failed_train:"训练失败",fusion_teacher_failed:"等待教师",unverified:"核验中",completed_with_failures:"有失败记录"};

function combinationProgress(group){
    const label=COMBINATION_STATUS[group.state]||STATUS.unknown;
    return group.state==="training"&&group.epoch!=null?`${label} · 第 ${num(group.epoch)}/50 轮 · ${num(group.updates)} 步`:label;
}

function combinationFreshness(queue){
    if(!queue.connected||Date.now()/1000-queue.observed_at>150)return "连接暂不可用 · 上次快照";
    return `采集于 ${clock(queue.observed_at)}（北京时间）`;
}

function renderCombinationOverview(queue){
    const panel=$("sonar-combination-overview");
    panel.hidden=!queue?.seeds?.["0"];
    if(panel.hidden)return;
    const active=Object.entries(queue.seeds).flatMap(([seed,groups])=>groups
        .filter(group=>["training","preflight","preparing"].includes(group.state)).map(group=>[seed,group]));
    const running=active.map(([seed,group])=>`${COMBINATION_NAMES[group.name]} · seed ${seed} · ${combinationProgress(group)}`);
    panel.innerHTML=`<div class="section-top"><h2>Train2655 组合队列</h2><button type="button" class="outline-button" data-id="comparisons">查看 Val885 对比</button></div>
        <p class="result-note">seed 0 新组合已完成 ${num(queue.seed0_completed)} / ${num(queue.seed0_total)} · ${e(combinationFreshness(queue))}</p>
        ${running.length?`<ul class="combination-running">${running.map(item=>`<li>${e(item)}</li>`).join("")}</ul>`:""}`;
}

function sonar2655Combinations(overview){
    const queue=overview.sonar_2655_combinations;
    if(!queue?.seeds?.["0"])return "";
    const diff=value=>value.toLocaleString("en-US",{signDisplay:"exceptZero",minimumFractionDigits:2,maximumFractionDigits:2,style:"decimal"});
    const table=(seed,groups)=>{
        const row=group=>{
            const scores=group.final;
            const latest=group.latest;
            const baseline=group.sonar_mirror?"a-flip":"a";
            const delta=group.deltas[baseline];
            const change=delta?`${diff(100*delta.mAP)} / ${diff(100*delta.AP75)}`:group.name===baseline?"基线":"—";
            const progress=combinationProgress(group);
            return `<tr><th scope="row">${e(COMBINATION_NAMES[group.name])}</th><td>${e(progress)}</td>`+
                ["mAP","AP50","AP75"].map(k=>`<td>${pct(scores?.[k])}</td>`).join("")+
                `<td>${latest&&!scores?`第 ${num(latest.epoch)} 轮 ${pct(latest.scores.mAP)}`:"—"}</td>`+
                `<td>${e(change)}</td></tr>`;
        };
        return `<h4>Seed ${e(seed)}</h4><div class="table-wrap"><table><thead><tr><th scope="col">组别</th><th scope="col">状态</th>
            <th scope="col">末轮 mAP</th><th scope="col">末轮 AP50</th><th scope="col">末轮 AP75</th><th scope="col">训练中最新 mAP</th><th scope="col">相对同块基线 ΔmAP / ΔAP75（百分点）</th>
            </tr></thead><tbody>${groups.map(row).join("")}</tbody></table></div>`;
    };
    const block=(mirror,title,baseline)=>{
        const groupsBySeed=Object.entries(queue.seeds).map(([seed,groups])=>[seed,groups.filter(group=>group.sonar_mirror===mirror)]);
        const tables=groupsBySeed.filter(([,groups])=>groups.length).map(([seed,groups])=>table(seed,groups)).join("");
        return tables?`<section class="combination-block" aria-label="${e(title)}"><h3>${e(title)}</h3>`+
            `<p class="result-note">同 seed 基线为 ${e(baseline)}。</p>${tables}</section>`:"";
    };
    const teacher=queue.fusion_teacher;
    const scores=teacher?.scores;
    const scoreNote=scores?.paired?`同一声呐候选上的 mAP：无相机 ${pct(scores.acoustic_candidates?.mAP)}、真配 ${pct(scores.paired.mAP)}、置换 ${pct(scores.permuted?.mAP)}。`:"";
    return `<p class="result-note">5090 · 原图 Val885 · 第 50 轮 actual raw · ${e(combinationFreshness(queue))}</p>`+
        block(true,"声呐镜像训练","A＋镜像")+block(false,"声呐原图训练","原 A")+
        `<p class="result-note">融合教师 · ${e(COMBINATION_STATUS[teacher?.state]||STATUS.unknown)}。${e(scoreNote)}</p>`;
}

function sonar2655PairedScores(overview){
    const results=overview.sonar_2655_combinations?.score_fusion;
    if(!results||!Object.keys(results).length)return "";
    const rows=Object.entries(results).map(([name,scores])=>`<tr><th scope="row">${e(COMBINATION_NAMES[name])}</th>`+
        ["original","paired","permuted"].map(key=>`<td>${pct(scores[key])}</td>`).join("")+"</tr>");
    return `<div class="table-wrap"><table><thead><tr><th scope="col">学生</th><th scope="col">纯声呐 mAP</th><th scope="col">真配相机 mAP</th><th scope="col">置换相机 mAP</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`+
        '<p class="result-note">同一批 Val885，使用已保存的原图检测结果。相机缺失时回退原声呐分数。</p>';
}
function heading(){
    const d=S.detail;if(!d){$("detail-heading").innerHTML='<h2>训练详情</h2>';return;}
    const t=d.timing||{},history=d.scope==="history";
    const startNote=t.start_source==="MMEngine session"?"运行目录时间":"训练开始";
    const dates=`${startNote} ${runStamp(d)}${t.ended_at!=null?` · 结束 ${dateKey(t.ended_at)} ${clock(t.ended_at)}`:history&&t.last_log_at!=null?` · 最后日志 ${dateKey(t.last_log_at)} ${clock(t.last_log_at)}`:""} · 北京时间`;
    $("detail-heading").innerHTML=`<div><h2>${history?`<span class="record-label">${e(recordLabel(d))}</span> `:""}${e(friendly(d))} <span class="metric-label">${e(d.configuration?.model||"")}</span></h2><p>${e(d.host)} · ${e(d.configuration?.legacy?`${d.run_path}/${d.timing?.session||""}`:history?d.id.replace("history:",""):(d.experiment_name||d.id))}</p><p class="run-dates">${e(dates)}</p></div><div class="detail-tag">${badge(d)}<br><span>采集于 ${time(d.observed_at)}</span></div>`;
}
function stat(label,value,note=""){return `<div class="stat"><label>${e(label)}</label><strong>${value}</strong><small>${e(note)}</small></div>`;}
function empty(title,description){return `<div class="empty-panel"><div class="empty-symbol">◌</div><strong>${e(title)}</strong>${e(description)}</div>`;}
function stateNotice(d){const state=freshState(d);if(state==="archived")return `<div class="notice info">从旧训练产物导入的历史快照，${d.archive_imported_at?`导入于 ${dateKey(d.archive_imported_at)} ${clock(d.archive_imported_at)}。`:""}每个时间目录单列一次启动；最终完成状态尚未核实。旧评测在「验证结果」及「旧工具实验结果」中单列，raw/EMA 身份待核实。${d.mirrors?.length?`另有 ${d.mirrors.length} 份相同内容镜像，已合并。`:""}</div>`;if(state==="offline")return `<div class="notice">连接已中断，以下为 ${time(d.observed_at)} 的最后快照。恢复连接后自动更新。${d.error?`<br>${e(d.error)}`:""}</div>`;if(state==="stale")return '<div class="notice">训练日志暂未更新，可能正在验证、保存，或进程已停止。当前状态待确认，ETA 暂停显示。</div>';if(state==="failed")return `<div class="notice">此记录已失败。${e(d.error||"请查看运行日志。")}</div>`;if(state==="completed"&&d.progress?.current<d.progress?.total)return '<div class="notice info">该训练记录已完成。曲线按日志写入间隔保留最后采样点，累计更新显示最后一条日志的位置。</div>';if(state==="stopped")return '<div class="notice info">此尝试已停止，下面保留停止前的进度与记录。</div>';if(state==="attention")return '<div class="notice">最近一次记录出现非有限数值，请查看运行日志及训练状态。</div>';return "";}
function lossComponents(last){
    const keys=Object.keys(last||{});
    const det=suffix=>keys.find(key=>!key.startsWith("kd/")&&key.endsWith(suffix));
    return [["loss","总损失","#127c65"],[det("/loss_cls"),"分类","#6d8fae"],
        [det("/loss_bbox"),"定位","#c99957"],[det("/loss_obj"),"目标性","#a59abf"],
        ["kd/loss_obj","KD 目标性","#ca5c47"],["kd/loss_cls","KD 分类","#367d87"],
        ["kd/loss_bbox","KD 定位","#7b668f"]]
        .filter(([key])=>keys.includes(key));
}
function monitorPanel(d){const p=d.progress||{},l=d.last||{},latest=d.latest_val;const components=lossComponents(l);return `${stateNotice(d)}<div class="stat-grid">${stat("累计优化更新",num(p.current),`共 ${num(p.total)} 次 · ${num(p.percent,2)}%`)}${stat("训练速度",p.seconds_per_iter!=null?`${num(p.seconds_per_iter,3)}<span class="metric-label"> s/步</span>`:"—",`本轮 ${num(p.in_epoch)} / ${num(p.steps_per_epoch)} 步`)}${stat("最新训练 loss",num(l.loss,3),"训练损失，不代表检测精度")}${stat("最新 val mAP@[.5:.95]",latest?pct(latest.metrics?.pooled?.mAP):"—",latest?`epoch ${latest.epoch} · actual raw`:d.configuration?.legacy?"已有旧评测请查看验证结果":"每 10 epoch 验证一次")}</div><div class="section-top"><h3>训练损失</h3><div class="chart-controls"><select class="select-control" id="curve-range" aria-label="曲线显示范围"><option value="recent" ${S.range==="recent"?"selected":""}>最近 10 epoch</option><option value="all" ${S.range==="all"?"selected":""}>全部训练</option></select><label class="tiny-option"><input id="log-scale" type="checkbox" ${S.logScale?"checked":""}>对数纵轴</label></div></div><div class="legend">${components.map(([k,t,c])=>`<span style="--c:${c}">${t}</span>`).join("")}</div><div class="chart-wrap"><canvas class="chart" id="loss-chart" aria-label="训练损失曲线"></canvas><div id="chart-tip" class="chart-tip" hidden></div></div><div class="chart-foot"><span>横轴：累计优化更新 · 原始记录，无平滑</span><span>${num(d.record_count)} 条记录，展示 ${num(chartRows().length)} 个采样点</span></div><div class="small-charts"><div><div class="section-top"><h3>学习率</h3><p>当前 ${l.lr!=null?Number(l.lr).toExponential(2):"—"}</p></div><canvas class="chart" id="lr-chart" aria-label="学习率曲线"></canvas></div><div><div class="section-top"><h3>每步耗时</h3><p>单位：秒</p></div><canvas class="chart" id="speed-chart" aria-label="训练速度曲线"></canvas></div></div>`;}
function metricRow(label,m){return `<tr><td>${e(label)}</td>${["mAP","AP50","AP75","AR1"].map(k=>`<td>${pct(m?.[k])}</td>`).join("")}</tr>`;}
function metricTable(rows){return `<div class="table-wrap"><table><thead><tr><th>类别 / 范围</th><th>mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>AR1</th></tr></thead><tbody>${rows}</tbody></table></div>`;}
function validationScenes(metrics){
    const scenes=Object.entries(metrics.per_scene||{});
    if(!scenes.length)return "";
    const weakest=metrics.lowest_AP_scene;
    const label=key=>{
        const [cls,placement,motion]=key.split("|");
        const name=(CLASS[cls]||cls).split(" · ")[0];
        const trajectory={L_to_R:"左右扫拍",ellipse:"椭圆",flyby:"flyby"}[motion]||motion;
        return [name,placement==="floor"?"地面":"常规",trajectory].join(" · ");
    };
    return `<div class="table-title">逐场景验证结果</div>${weakest?`<p class="result-note">最低场景 AP · ${e(label(weakest))} · ${pct(metrics.lowest_AP)}</p>`:""}${metricTable(scenes.map(([scene,v])=>metricRow(`${label(scene)} · ${v.images} 图`,v.metrics)).join(""))}`;
}
function validationPanel(d){if(d.configuration?.legacy)return legacyValidationPanel(d);const results=d.results||[];if(!results.length)return stateNotice(d)+empty("还没有已落盘的验证结果",d.configuration?.legacy?"此旧运行尚未接入已确认权重身份与协议的验证产物。":"每 10 epoch 评估一次 val；在首轮验证完成前，这里保持为空。")+'<p class="result-note">训练 loss 与 val mAP 分开展示。历史记录若没有已确认的 actual raw val 产物，也不会补写分数。</p>';let selected=S.epoch==="latest"?results.at(-1):results.find(r=>String(r.epoch)===S.epoch)||results.at(-1);const m=selected.metrics||{},pooled=m.pooled||{};return `${stateNotice(d)}<div class="section-top"><h3>val · actual raw ${selected.final?"· 最终评价":"· 训练中监测"}</h3><select class="select-control" id="val-epoch" aria-label="选择验证轮次"><option value="latest" ${S.epoch==="latest"?"selected":""}>最新一次 · epoch ${results.at(-1).epoch}</option>${results.map(r=>`<option value="${r.epoch}" ${String(r.epoch)===S.epoch?"selected":""}>epoch ${r.epoch}${r.final?" · 最终":""}</option>`).join("")}</select></div><div class="stat-grid">${stat("val mAP@[.5:.95]",pct(pooled.mAP),`epoch ${selected.epoch} · pooled COCOeval`)}${stat("AP50",pct(pooled.AP50),"IoU = 0.50")}${stat("AP75",pct(pooled.AP75),"IoU = 0.75")}${stat("AR1",pct(pooled.AR1),"每张图最多 1 个检测框")}</div><div class="table-title">逐类验证结果</div>${metricTable(metricRow("全部类别 · pooled",pooled)+Object.entries(m.per_class||{}).map(([k,v])=>metricRow(CLASS[k]||k,v)).join(""))}${validationScenes(m)}<div class="table-title">逐录音验证结果</div>${metricTable(Object.entries(m.per_recording||{}).map(([k,v])=>metricRow(`${k} · ${v.images} 图`,v.metrics)).join(""))}<p class="result-note">逐录音结果不能简单平均成 pooled mAP。当前分数来自 val，最终权重按本运行的预设轮次选取。此表展示 actual raw val。</p><div class="path-line">来源：${e(selected.path)}</div>`;}
function definitions(rows){return `<dl class="definition">${rows.map(([k,v])=>`<div><dt>${e(k)}</dt><dd>${e(v??"未记录")}</dd></div>`).join("")}</dl>`;}
function legacyRecipe(d){const c=d.configuration||{};return `${stateNotice(d)}<section class="recipe-box"><h3>旧运行的实际配置</h3>${definitions([["原始实验名",d.experiment_name],["来源主机",d.host],["模型",c.model],["epochs / batch / seed",`${num(c.epochs)} / ${num(c.batch)} / ${num(c.seed)}`],["开始时间",runStamp(d)],["数据与评价协议","沿用该次历史配置，不套用本轮划分与 epoch 200 规则"]])}</section><div class="path-line">run：${e(d.run_path)}${(d.mirrors||[]).map(v=>`<br>镜像：${e(v)}`).join("")}</div><details class="raw-detail" id="config-detail" ${S.configOpen?"open":""}><summary>查看旧运行的完整配置</summary><pre>${e(d.config_text||"未找到配置")}</pre></details>`;}
function augmentationLabel(value){if(value==null)return "未记录";if(!value)return "无";if(typeof value==="string")return value;if(!Array.isArray(value.scale_range))return "有";return `等比缩放 ${value.scale_range.join("–")} 倍 / 平移 ±${value.translate_fraction*100}% / 尝试概率 ${value.probability*100}%`;}
function recipePanel(d){if(d.configuration?.legacy)return legacyRecipe(d);const c=d.configuration||{},o=c.optimizer||{},p=d.progress||{};return `<div class="recipe-grid"><section class="recipe-box"><h3>数据划分</h3>${definitions([["train / val",`${num(c.train_images)} / ${num(c.val_images)} 张`],["train / val 录音数",c.train_recordings!=null?`${c.train_recordings} / ${c.val_recordings}`:null],["train / val 来源组",c.train_groups!=null?`${c.train_groups} / ${c.val_groups}`:null],["当前输入",c.modality==="sonar"?"声呐图 + 声呐框":"相机图 + 相机框"],["标注语义",d.scope==="history"?"见该版本标注说明":c.modality==="sonar"?"已审核可见回波框":"原始 SD 框 / 助手补充标注"],["test", "本看板不执行 test 评价"]])}</section><section class="recipe-box"><h3>模型与训练预算</h3>${definitions([["模型",c.model],["角色",c.modality==="sonar"?(c.distillation?"sonar-only 蒸馏学生":"sonar-only 学生基线"):"camera-only teacher"],["初始化",c.resumed_updates?`第 10 轮检查点 · ${num(c.resumed_updates)} 步`:c.fresh_coco?"fresh COCO backbone / neck":"见原始配置"],["蒸馏",c.distillation?"有":"无"],["epochs / batch / seed",`${num(c.epochs)} / ${num(c.batch)} / ${num(c.seed)}`],["总优化更新",num(p.total)],["数据增广",augmentationLabel(c.augmentation)]])}</section><section class="recipe-box"><h3>优化与输入处理</h3>${definitions([["优化器",o.type],["初始学习率",o.lr],["momentum / weight decay",`${o.momentum??"—"} / ${o.weight_decay??"—"}`],["梯度裁剪",c.clip_grad?.max_norm!=null?`max_norm ${c.clip_grad.max_norm}`:null],["输入", c.input_summary||"见实际 pipeline"],["精度",c.wrapper==="AmpOptimWrapper"?"AMP":"FP32"],["日程",(c.schedule||[]).map(x=>`${x.type.replace(/LR$/,"")} ${x.begin}–${x.end} ep`).join(" · ")||null]])}</section><section class="recipe-box"><h3>评价规则</h3>${definitions([["训练中监测",d.scope==="current"?"每 10 epoch · val · actual raw":"仅展示已确认的 actual raw val 产物"],["主权重",c.checkpoint_selection||(c.epochs!=null?`固定 epoch ${c.epochs} actual raw`:"未记录")],["EMA","单独导出，不替代主权重"],["score / NMS",`${c.test_cfg?.score_thr??"—"} / ${c.test_cfg?.nms?.iou_threshold??"—"}`],["每图最大检测框",c.test_cfg?.max_per_img],["最终 checkpoint",d.artifacts?.final_checkpoint?"已存在":"尚未生成"],["raw / EMA 导出",`${d.artifacts?.raw_export?"已有":"未生成"} / ${d.artifacts?.ema_export?"已有":"未生成"}`]])}</section></div>${c.development_history?'<p class="protocol-note">本轮划分依据旧 val/test 诊断调整，属于开发协议。覆盖更多已知条件不等于获得独立泛化证据；声呐可见回波框与补充相机标注均保留助手审核血缘。</p>':""}<details class="raw-detail" id="config-detail" ${S.configOpen?"open":""}><summary>查看实际配置与数据指纹</summary><div class="path-line">数据 SHA256：${e(c.dataset_sha256||"未记录")}<br>初始化 SHA256：${e(c.initialization_sha256||"未记录")}<br>run：${e(d.run_path)}</div><pre>${e(d.config_text||"此记录没有可读取的 resolved config。")}</pre></details>`;}
function logsPanel(d){return `${stateNotice(d)}<div class="section-top"><h3>最近 ${d.logs?.length||0} 行日志</h3><label class="tiny-option"><input id="follow-log" type="checkbox" ${S.follow?"checked":""}>跟随底部</label></div><pre class="logs" id="log-output">${e((d.logs||[]).join("\n")||"暂无日志")}</pre><div class="path-line">${e(d.log_path)}<br>数据采集 ${time(d.observed_at)} · 日志${age(d.log_age)}</div>`;}
function finalVal50(run){
    const latest=run?.latest_val;
    return latest?.final&&latest.epoch===50?latest.metrics?.pooled:null;
}
function sonarBaselineComparison(run){
    const baseline=run?.sonar_baseline;
    const latest=run?.experiment_name==="sonar_s_baseline_4787"&&finalVal50(run)?run.latest_val.metrics:null;
    const fields=["mAP","AP50","AP75","AR1"];
    const cmold=[.7345,.4729,.7741,.661,.943,.764,.718];
    const cmhd=[.874,.565,.870,.770,null,null,.799];
    const localScores=metrics=>[
        ...Object.keys(CLASS).map(key=>metrics?.per_class?.[key]?.mAP),
        ...fields.map(key=>metrics?.pooled?.[key])
    ];
    const cells=scores=>scores.map(value=>`<td>${pct(value)}</td>`).join("");
    return `<p class="result-note">本项目使用 4,787 张声呐图训练，固定第 50 轮 actual raw。表内均为纯声呐、无蒸馏结果。</p>
    <div class="table-wrap"><table><thead><tr><th>模型与评价集</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>mAR@1</th></tr></thead><tbody>
    <tr><td>本项目 YOLOX-S · Val445</td>${cells(localScores(baseline?.val445||latest))}</tr>
    ${baseline?`<tr><td>本项目 YOLOX-S · Test608</td>${cells(localScores(baseline.test608))}</tr>`:""}
    <tr><td><a href="https://doi.org/10.1109/ACCESS.2026.3666096">CMOLD · 论文测试集（表 4–5）</a></td>${cells(cmold)}</tr>
    <tr><td><a href="https://www.mdpi.com/1424-8220/26/14/4340#sensors-26-04340-t006">CMHD YOLOX-S-Ghost · UXO† 测试集（表 6）</a></td>${cells(cmhd)}</tr></tbody></table></div>
    <p class="result-note">论文值采用各自的测试划分与标注。${baseline?"Test608 限常规左右扫拍，部分录音与 Train 共 GoPro 母片。":""}</p>`;
}
function cameraScaleComparison(overview){
    const current=overview.current||[];
    const fields=["mAP","AP50","AP75","AR100"];
    const models=[
        {name:"YOLOX-S",id:"camera_s",reference:"40.5%"},
        {name:"YOLOX-M",id:"camera_teacher",reference:"46.9%"},
        {name:"YOLOX-L",id:"camera_l",reference:"49.7%"}
    ];
    const rows=models.map(model=>{
        const run=current.find(r=>r.id===model.id);
        const scores=model.id==="camera_teacher"?overview.camera_scale_m_val445:finalVal50(run);
        const cells=scores?fields.map(key=>`<td>${pct(scores[key])}</td>`).join(""):`<td>${e(STATUS[run?.state]||"待测")}</td><td>—</td><td>—</td><td>—</td>`;
        return `<tr><td>${model.name}</td>${cells}<td>${model.reference}</td></tr>`;
    }).join("");
    return `<div class="table-wrap"><table><thead><tr><th>模型</th><th>Val445 mAP@[.5:.95]</th><th>AP50</th><th>AP75</th><th>mAR@100</th><th>作者 COCO test mAP</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="result-note">本项目统一比较 Val445 的第 50 轮 actual raw。M 使用存档预测复算。S/L 与 M 的 COCO 初始化权重来源不同。 <a href="https://github.com/Megvii-BaseDetection/YOLOX#standard-models">YOLOX 作者的 COCO 参考指标</a></p>`;
}
function cameraTeacherComparison(baseline){
    if(!baseline)return empty("等待读取相机基线","数据加载后显示 Val445、Test608 和 CMOLD。");
    const {val445,test608,epoch}=baseline;
    // CMOLD Table 3 camera row and Table 4 teacher columns.
    const localScores=metrics=>[
        ...Object.keys(CLASS).flatMap(key=>[metrics.per_class[key]?.mAP,metrics.per_class[key]?.AR100]),
        metrics.pooled.mAP,metrics.pooled.AR100
    ];
    const cmold=[.9756,.9837,.9186,.9382,.9749,.9817,.958,.969];
    const cells=scores=>scores.map(value=>`<td>${pct(value)}</td>`).join("");
    return `<p class="result-note">本项目使用 4,787 张训练图，固定第 ${num(epoch)} 轮 actual raw。AP 与 AR 在 IoU 0.50–0.95 上平均。</p>
    <div class="table-wrap"><table><thead><tr><th>评价集</th><th>炸弹 AP</th><th>AR</th><th>迫击炮 AP</th><th>AR</th><th>燃烧弹 AP</th><th>AR</th><th>mAP</th><th>mAR</th></tr></thead><tbody>
    <tr><td>本项目 · Val445</td>${cells(localScores(val445))}</tr>
    <tr><td>本项目 · Test608</td>${cells(localScores(test608))}</tr>
    <tr><td><a href="https://doi.org/10.1109/ACCESS.2026.3666096">CMOLD 相机教师（表 3–4）</a></td>${cells(cmold)}</tr>
    </tbody></table></div>
    <p class="result-note">AP50 / AP75 分别为 Val445 ${pct(val445.pooled.AP50)} / ${pct(val445.pooled.AP75)}，Test608 ${pct(test608.pooled.AP50)} / ${pct(test608.pooled.AP75)}，CMOLD 99.70% / 99.70%。</p>
    <p class="result-note">本项目 AR 与 mAR 取 maxDets=100。CMOLD 的 mAR 取表 3 的 AR@100，表 4 的逐类 AR 未注明 maxDets。CMOLD 未披露相机教师评价集的构成。Test608 含炸弹 120 张、迫击炮 146 张、燃烧弹 342 张。炸弹录音此前用于 Val，炸弹和燃烧弹测试录音均与部分 Train 共用 GoPro 母片。</p>`;
}
function recordingFinal(run){
    const latest=run?.latest_val;
    return latest?.final&&latest.epoch===50?latest.metrics:null;
}
function recordingResumeComparison(overview){
    const {recording_resume_a:a,recording_resume_b:b}=overview.resume_val||{};
    if(!overview.current.some(run=>run.id==="recording_resume_a"))return "";
    const fields=["mAP","AP50","AP75"];
    const rows=[10,20,30,40,50].map(epoch=>{
        const scores=fields.map(key=>{
            const left=a?.[epoch]?.[key],right=b?.[epoch]?.[key];
            const delta=Number.isFinite(left)&&Number.isFinite(right)?((right-left)*100):null;
            return `<td>${pct(left)}</td><td>${pct(right)}</td><td>${delta==null?"—":`${delta>=0?"+":""}${delta.toFixed(2)} pp`}</td>`;
        });
        return `<tr><td>${epoch}${epoch===50?"（末轮）":""}</td>${scores.join("")}</tr>`;
    });
    return `<p class="result-note">A 纯声呐，B 加清晰相机 Top-1 KD。两组在同一张 RTX 5090 D v2 上从第 10 轮续训。Val1045 采用纯声呐输入和 actual raw 权重。</p>
    <div class="table-wrap"><table><thead><tr><th>轮次</th>${fields.map(key=>`<th>${key} A</th><th>${key} B</th><th>${key} B−A</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function recordingHalfComparison(overview){
    if(!overview.current.some(run=>run.id==="recording_half_a"))return "";
    const {recording_half_a:a,recording_half_b:b}=overview.half_val||{};
    const {recording_resume_a:fullA,recording_resume_b:fullB}=overview.resume_val||{};
    const delta=(left,right)=>{
        if(!Number.isFinite(left)||!Number.isFinite(right))return "—";
        const value=(right-left)*100;
        return `${value>=0?"+":""}${value.toFixed(2)} pp`;
    };
    const rows=[20,40,60,80,100].map(epoch=>{
        const x=a?.[epoch]?.mAP,y=b?.[epoch]?.mAP;
        const u=fullA?.[epoch/2]?.mAP,v=fullB?.[epoch/2]?.mAP;
        const values=[num(epoch*242),pct(u),pct(x),pct(v),pct(y),delta(u,v),delta(x,y)];
        return `<tr>${values.map(value=>`<td>${value}</td>`).join("")}</tr>`;
    });
    return `<p class="result-note">同 5090、同 Val1045。半量组在原 34 条录音内均匀抽帧。两种数据量按相同更新步数比较 pooled mAP。</p>
    <div class="table-wrap"><table><thead><tr><th>更新步数</th><th>全量 A</th><th>半量 A</th><th>全量 B</th><th>半量 B</th><th>全量 B−A</th><th>半量 B−A</th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function recordingRepartitionComparison(overview){
    const current=overview.current||[];
    const a=current.find(run=>run.id==="recording_a"),b=current.find(run=>run.id==="recording_b"),teacher=current.find(run=>run.id==="recording_teacher");
    const fields=["mAP","AP50","AP75"];
    const scoreCells=metrics=>Object.keys(CLASS).map(key=>`<td>${pct(metrics?.per_class?.[key]?.mAP)}</td>`).join("")+fields.map(key=>`<td>${pct(metrics?.pooled?.[key])}</td>`).join("");
    const statusLabel=run=>{if(!run)return "未接入";if(run.id==="recording_b"&&run.state==="offline")return "等待教师完成后启动";const state=STATUS[run.state]||run.state||"未知";const progress=run.progress?.percent;return run.state==="training"&&progress!=null?`${state} · ${num(progress,1)}%`:state;};
    const row=(name,run,host)=>`<tr><td>${name}</td><td>${host}</td>${scoreCells(recordingFinal(run))}<td>${statusLabel(run)}</td></tr>`;
    const difference=(x,y)=>{if(typeof x!=="number"||typeof y!=="number")return "—";const value=(x-y)*100;return `${value>=0?"+":""}${value.toFixed(2)} pp`;};
    const ma=recordingFinal(a),mb=recordingFinal(b);
    const delta=ma&&mb?`<tr><td>A → B 差值</td><td>GPU 不同</td>${Object.keys(CLASS).map(key=>`<td>${difference(mb.per_class?.[key]?.mAP,ma.per_class?.[key]?.mAP)}</td>`).join("")}${fields.map(key=>`<td>${difference(mb.pooled?.[key],ma.pooled?.[key])}</td>`).join("")}<td>不是纯 KD 因果估计</td></tr>`:"";
    return `<p class="result-note">冻结新划分：Train 3,872 / Val 1,045 / Test 973 对，按整条声呐录音与场次内时间块分组。A 为纯声呐 YOLOX-S，B 为同一学生加清晰相机 YOLOX-M 的固定 Top-1 objectness/分类蒸馏；均固定第 50 轮 actual raw。A 在 RTX 5060 Ti、B 与教师在本机外 RTX 5090 D v2 上训练，因此 B−A 同时包含设备和 KD 差异，不能当作纯 KD 效应。Test 973 只作同场次开发对照，A/B 都完成并冻结权重后才读取。</p>
    <div class="table-wrap"><table><thead><tr><th>运行</th><th>设备</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>Val1045 mAP</th><th>AP50</th><th>AP75</th><th>状态</th></tr></thead><tbody>
    ${row("A · 纯声呐，无 KD",a,"RTX 5060 Ti")}
    ${row("B · 相机 M Top-1 KD",b,"RTX 5090 D v2")}
    ${delta}
    ${row("相机 M 教师 · 仅相机",teacher,"RTX 5090 D v2")}
    </tbody></table></div>
    <p class="result-note">教师行是相机模态读数，与纯声呐 A/B 不同输入，不能横向当作同一任务的第三名参赛者。Val1045 分数是 pooled COCOeval；逐录音结果需单独报告，不能把逐录音均值与 pooled 混称。新增 50 对为助手目视标注，尚无专家复核。</p>`;
}
function recordingTestComparison(overview){
    const results=overview.repartition_results||{},a=results.a?.test,b=results.b?.test;
    if(!a?.pooled||!b?.pooled)return "";
    const fields=["mAP","AP50","AP75"];
    const scoreCells=metrics=>Object.keys(CLASS).map(key=>`<td>${pct(metrics?.per_class?.[key]?.mAP)}</td>`).join("")+fields.map(key=>`<td>${pct(metrics?.pooled?.[key])}</td>`).join("");
    const difference=(x,y)=>{if(typeof x!=="number"||typeof y!=="number")return "—";const value=(x-y)*100;return `${value>=0?"+":""}${value.toFixed(2)} pp`;};
    const row=(name,metrics,host)=>`<tr><td>${name}</td><td>${host}</td>${scoreCells(metrics)}</tr>`;
    const delta=`<tr><td>A → B 差值</td><td>GPU 不同</td>${Object.keys(CLASS).map(key=>`<td>${difference(b.per_class?.[key]?.mAP,a.per_class?.[key]?.mAP)}</td>`).join("")}${fields.map(key=>`<td>${difference(b.pooled?.[key],a.pooled?.[key])}</td>`).join("")}</tr>`;
    return `<p class="result-note">这是 A/B 权重与评价协议冻结后才读取的 Test973 独立复算结果。Test 仅作同场次开发对照：整条声呐录音与场次内时间块不跨集合，但完整 GoPro 母片仍跨集合。A 在 RTX 5060 Ti、B 在 RTX 5090 D v2 上训练，B−A 不是纯 KD 因果估计。</p>
    <div class="table-wrap"><table><thead><tr><th>运行</th><th>设备</th><th>炸弹 AP</th><th>迫击炮 AP</th><th>燃烧弹 AP</th><th>Test973 mAP</th><th>AP50</th><th>AP75</th></tr></thead><tbody>
    ${row("A · 纯声呐，无 KD",a,"RTX 5060 Ti")}
    ${row("B · 相机 M Top-1 KD",b,"RTX 5090 D v2")}
    ${delta}
    </tbody></table></div>
    <p class="result-note">Test 逐录音结果仍需按录音单独报告；不能把逐录音均值与 pooled COCOeval 混称。</p>`;
}
function recentTable(block){
    const cells=row=>row.map((value,i)=>`<td>${e(typeof value==="number"?(/mAP|^AP|^AR@/.test(block.columns[i])?pct(value):num(value)):(value??"—"))}</td>`).join("");
    return `<div class="table-wrap"><table><thead><tr>${block.columns.map(name=>`<th scope="col">${e(name)}</th>`).join("")}</tr></thead><tbody>${block.rows.map(row=>`<tr>${cells(row)}</tr>`).join("")}</tbody></table></div><p class="result-note">${e(block.note)}</p>`;
}
function cmoldComparison(overview){
    if(!overview.current.some(run=>run.id==="cmold_topk_b"))return "";
    const a=overview.cmold_val?.cmold_topk_a||{},b=overview.cmold_val?.cmold_topk_b||{};
    const rows=[10,20,30,40,50].map(epoch=>{
        const left=a[epoch]?.mAP,right=b[epoch]?.mAP;
        return ["第 "+epoch+" 轮",pct(left),pct(right),
            Number.isFinite(left)&&Number.isFinite(right)?`${((right-left)*100>=0?"+":"")}${((right-left)*100).toFixed(2)} pp`:"—"];
    });
    return recentTable({columns:["检查点","A 纯声呐 mAP","B CMOLD mAP","B − A"],rows,
        note:"Train4787 / Val445，RTX 5060 Ti。两组固定轮次的 actual raw 指标会随产物更新，第 50 轮差值为主结果。"});
}
let comparisonMarkup;
function sonar2655Comparison(overview){
    const results=overview.sonar_2655_test||{};
    if(!Object.keys(results).length)return "";
    const fields=["mAP","AP50","AP75","AR1","AR10","AR100"];
    const rows=Object.entries({t:"T · 纯声呐教师 M",a:"A · 纯声呐学生 S",b:"B · 普通声呐 KD",c:"C · 相机到声呐 CMOLD"});
    const score=group=>results[group]?.pooled?.mAP;
    const differences=[["b","a"],["c","a"],["c","b"]].filter(([x,y])=>score(x)!=null&&score(y)!=null)
        .map(([x,y])=>`${x.toUpperCase()}−${y.toUpperCase()} ${(100*(score(x)-score(y))).toFixed(2)} pp`);
    return `<p class="result-note">四组固定原声呐 Test885、第 50 轮 actual raw 和 RTX 5090 D v2。学生主对照为 B−A、C−A、C−B。</p>
    <div class="table-wrap"><table><thead><tr><th>组别</th><th>mAP</th><th>AP50</th><th>AP75</th><th>AR@1</th><th>AR@10</th><th>AR@100</th></tr></thead><tbody>
    ${rows.map(([group,name])=>`<tr><td>${e(name)}</td>${fields.map(key=>`<td>${pct(results[group]?.pooled?.[key])}</td>`).join("")}</tr>`).join("")}
    </tbody></table></div>${differences.length?`<p class="result-note">${e(differences.join(" · "))}</p>`:""}`;
}
function renderComparisons(){
    const target=$("comparison-content"),overview=S.overview;
    if(!overview){target.innerHTML=empty("正在读取对比数据","等待看板连接。");return;}
    const find=id=>overview.current.find(run=>run.id===id);
    const sections=[
        ["Train2655 组合队列 · Val885",sonar2655Combinations(overview)],
        ["Train2655 双端推理分数融合 · Val885",sonar2655PairedScores(overview)],
        ["Train2655 第一轮 · 冻结声呐 Test885",sonar2655Comparison(overview)],
        ["CMOLD 多候选 · 同卡 Val445",cmoldComparison(overview)],
        ...(overview.recent_comparisons||[]).map(block=>[block.title,recentTable(block)]),
        ["Train1936 与 Train3872 · Val1045",recordingHalfComparison(overview)],
        ["同 5090 A/B 续训 · Val1045",recordingResumeComparison(overview)],
        ["新划分 · 跨设备 A/B（Val1045）",recordingRepartitionComparison(overview)],
        ["新划分 · 冻结后 Test973",recordingTestComparison(overview)],
        ["相机 YOLOX-M 基线与论文",cameraTeacherComparison(find("camera_teacher")?.camera_teacher_baseline)],
        ["第 1 组 · 纯声呐基线与论文",sonarBaselineComparison(find("sonar_student"))],
        ["第 2 组 · 纯相机模型规模对比",cameraScaleComparison(overview)]
    ].filter(([,table])=>table);
    const markup=sections.map(([title,table])=>`<section class="detail-section comparison-section"><h2>${e(title)}</h2>${table}</section>`).join("");
    if(markup!==comparisonMarkup){
        target.innerHTML=markup;
        comparisonMarkup=markup;
    }
}
function renderDetail(){const comparing=S.id==="comparisons";$("monitor-view").hidden=comparing;$("comparison-view").hidden=!comparing;$("page-label").textContent=comparing?"实验对比":"训练监控";if(comparing){renderComparisons();return;}if(S.id==="legacy-results"){renderLegacyCatalog();return;}document.querySelector(".tabs").hidden=false;heading();document.querySelectorAll(".tabs button").forEach(b=>{b.classList.toggle("active",b.dataset.panel===S.panel);b.setAttribute("aria-selected",String(b.dataset.panel===S.panel));});const box=$("detail-content"),d=S.detail;if(!d){box.innerHTML=empty("正在读取训练记录",S.error||"连接建立后会自动显示。");return;}const previousScroll=$("log-output")?.scrollTop||0;const panel={monitor:monitorPanel,validation:view=>(view.scope==="current"?'<button type="button" class="outline-button comparison-link" data-id="comparisons">查看实验对比</button>':"")+validationPanel(view),recipe:recipePanel,logs:logsPanel};box.innerHTML=panel[S.panel](d);if(S.panel==="logs"&&!S.follow)$("log-output").scrollTop=previousScroll;if(S.panel==="monitor")drawCharts();if(S.panel==="logs"&&S.follow){const log=$("log-output");log.scrollTop=log.scrollHeight;}}
async function loadDetail(){if(S.id==="comparisons"){renderDetail();return;}if(S.id==="legacy-results"){await loadLegacyCatalog();return;}const seq=++S.seq,id=S.id;try{const d=await get(`/api/run?id=${encodeURIComponent(id)}`);if(seq!==S.seq||id!==S.id)return;const before=S.detail;S.detail=d;if(before&&((S.panel==="recipe"&&before.config_text===d.config_text&&JSON.stringify(before.artifacts)===JSON.stringify(d.artifacts))||(S.panel==="validation"&&before.state===d.state&&JSON.stringify(before.results)===JSON.stringify(d.results)))){heading();return;}renderDetail();}catch(error){if(seq!==S.seq)return;if(!S.detail)$("detail-content").innerHTML=empty("暂时无法读取此记录",error.message);}}
async function refresh(){if(S.busy)return;S.busy=true;$("refresh").disabled=true;try{S.overview=await get("/api/overview");S.lastSync=Date.now()/1000;S.error=null;if(!linkedRun&&!S.detail&&!S.overview.current.some(run=>run.id===S.id)){S.id=S.overview.current[0]?.id||"comparisons";}renderNav();renderCards();await loadDetail();}catch(error){S.error=error.message;}finally{S.busy=false;$("refresh").disabled=false;syncLabel();}}
async function select(id,panel="monitor"){if(S.id===id&&S.panel===panel&&S.detail)return;S.id=id;history.replaceState(null,"",canLink(id)?"#"+encodeURIComponent(id)+(panel==="validation"?"/validation":""):location.pathname);S.detail=null;S.panel=panel;S.epoch="latest";S.configOpen=false;renderNav();renderCards();renderDetail();await loadDetail();}

function drawChart(id,keys,colors,options={}){const canvas=$(id);if(!canvas)return;const rows=chartRows(),ctx=canvas.getContext("2d");const rect=canvas.getBoundingClientRect(),width=rect.width,height=rect.height;if(width<=0)return;const ratio=window.devicePixelRatio||1;canvas.width=width*ratio;canvas.height=height*ratio;ctx.scale(ratio,ratio);const pad={l:43,r:15,t:20,b:30};const w=width-pad.l-pad.r,h=height-pad.t-pad.b;ctx.clearRect(0,0,width,height);ctx.font='10px "Segoe UI",sans-serif';ctx.fillStyle="#8b9d92";if(!rows.length){ctx.textAlign="center";ctx.fillText("等待首条训练迭代记录",width/2,height/2);return;}const transform=v=>options.log?Math.log10(Math.max(v,1e-9)):v;const values=rows.flatMap(r=>keys.map(k=>r[k])).filter(v=>typeof v==="number"&&Number.isFinite(v)&&(!options.log||v>0));if(!values.length)return;let min=options.log?Math.min(...values.map(transform)):0,max=Math.max(...values.map(transform));if(max===min)max=min+1;const range=max-min;max+=range*.08;const first=rows[0].iter,last=rows.at(-1).iter;const x=v=>pad.l+(v-first)/Math.max(1,last-first)*w,y=v=>pad.t+h-(transform(v)-min)/(max-min)*h;for(let i=0;i<=4;i++){const value=min+(max-min)*i/4,yp=pad.t+h-h*i/4;ctx.beginPath();ctx.strokeStyle="#ecf1ed";ctx.moveTo(pad.l,yp);ctx.lineTo(width-pad.r,yp);ctx.stroke();ctx.textAlign="right";const actual=options.log?10**value:value;ctx.fillText(actual>0&&actual<.01?actual.toExponential(0):actual>=1000?`${(actual/1000).toFixed(1)}k`:actual.toFixed(actual>=10?0:2),pad.l-9,yp+3);}for(let i=0;i<=4;i++){const value=first+(last-first)*i/4;ctx.textAlign=i===0?"left":i===4?"right":"center";ctx.fillText(Math.round(value).toLocaleString("en-US"),pad.l+w*i/4,height-8);}keys.forEach((key,j)=>{ctx.beginPath();ctx.strokeStyle=colors[j];ctx.lineWidth=key==="loss"?2:1.4;let pen=false;for(const row of rows){const value=row[key];if(typeof value!=="number"||!Number.isFinite(value)||(options.log&&value<=0)){pen=false;continue;}if(!pen){ctx.moveTo(x(row.iter),y(value));pen=true;}else ctx.lineTo(x(row.iter),y(value));}ctx.stroke();});if(id==="loss-chart"){canvas.onpointermove=event=>{const position=event.clientX-rect.left;const update=first+Math.max(0,Math.min(1,(position-pad.l)/w))*(last-first);const nearest=rows.reduce((a,b)=>Math.abs(b.iter-update)<Math.abs(a.iter-update)?b:a);const tip=$("chart-tip");tip.innerHTML=`更新 ${num(nearest.iter)} · epoch ${num(nearest.epoch)}<br>${keys.map((key,i)=>`<span style="color:${colors[i]}">●</span> ${e(key.startsWith("kd/")?key:key.split("/").at(-1))}: ${num(nearest[key],4)}`).join("<br>")}`;tip.hidden=false;tip.style.left=`${Math.max(0,Math.min(width-190,position+10))}px`;tip.style.top="30px";};canvas.onpointerleave=()=>{$("chart-tip").hidden=true;};}}
function chartRows(){const rows=S.detail?.series||[];if(S.range!=="recent"||!rows.length)return rows;const steps=S.detail?.progress?.steps_per_epoch;if(!steps)return rows;const threshold=rows.at(-1).iter-10*steps;return rows.filter(r=>r.iter>=threshold);}
function drawCharts(){const components=lossComponents(S.detail?.last);drawChart("loss-chart",components.map(([key])=>key),components.map(([, ,color])=>color),{log:S.logScale});drawChart("lr-chart",["lr"],["#4a8b76"]);drawChart("speed-chart",["time"],["#829eb1"]);}
document.addEventListener("click",event=>{const run=event.target.closest("[data-id]");if(run){select(run.dataset.id);return;}const tab=event.target.closest("[data-panel]");if(tab){S.panel=tab.dataset.panel;renderDetail();}});
document.addEventListener("keydown",event=>{const card=event.target.closest("article[data-id]");if(card&&["Enter"," "].includes(event.key)){event.preventDefault();select(card.dataset.id);}});
document.addEventListener("change",event=>{if(event.target.id==="curve-range"){S.range=event.target.value;renderDetail();}if(event.target.id==="val-epoch"){S.epoch=event.target.value;renderDetail();}if(event.target.id==="log-scale"){S.logScale=event.target.checked;drawCharts();}if(event.target.id==="follow-log")S.follow=event.target.checked;});
document.addEventListener("toggle",event=>{if(event.target.id==="config-detail")S.configOpen=event.target.open;},true);
$("search").addEventListener("input",event=>{S.query=event.target.value;renderNav();if(S.id==="legacy-results")renderLegacyCatalog();});$("refresh").addEventListener("click",refresh);$("pause").addEventListener("click",()=>{S.paused=!S.paused;syncLabel();if(!S.paused)refresh();});
$("history-toggle").addEventListener("click",()=>{showAllHistory=!showAllHistory;renderNav();});
window.addEventListener("resize",()=>{if(S.panel==="monitor")drawCharts();});
window.addEventListener("hashchange",()=>{
    const [id,panel]=route();
    if(canLink(id))select(id,panel);
});
setInterval(()=>{if(!S.paused&&!document.hidden)refresh();},5000);
if(S.id==="comparisons")renderDetail();
refresh();
