"use strict";

const $ = id => document.getElementById(id);
const cn = (location.hash === "#zh") || (location.hash !== "#en" && navigator.language.startsWith("zh"));
const t = (zh, en) => cn ? zh : en;
const states = {
  QUEUED:"排队中", HELD:"已暂挂", RUNNING:"运行中", PAUSING:"暂停中", PAUSED:"已暂停",
  COMPLETED:"已完成", REJECTED:"待复核", FAILED:"失败", CANCELLED:"已取消", INTERRUPTED:"已中断"
};
const stateName = s => cn ? states[s] : s.charAt(0) + s.slice(1).toLowerCase();
const modeName = mode => ({bend:t("弯曲","Bending"), twist:t("扭转","Twist"), axial:t("轴向","Axial")})[mode];
const short = id => id.slice(0, 8);
const backendName = s => s === "cpu" ? "CPU" : "CUDA";
const workspace = $("workspace"), dialog = $("dialog"), body = $("dialogBody");
let cfg, page = 0, selected = null, activeState, timer, chart, fetching = 0;
let queueRequest = 0, viewRequest = 0, modalRequest = 0;
function el(tag, content, cls) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = content;
  if (cls) node.className = cls;
  return node;
}
function add(parent, ...nodes) { parent.append(...nodes); return parent; }
function button(label, onClick, cls) {
  const b = el("button", label, cls);
  b.type = "button";
  b.onclick = async () => {
    b.disabled = true;
    try { await onClick(); } catch (e) { report(e); } finally { b.disabled = false; }
  };
  return b;
}
function report(err) {
  const box = dialog.open ? $("dialogError") : $("error");
  box.hidden = false;
  box.textContent = err.message || String(err);
}
function showModal(title) {
  modalRequest++;
  body.replaceChildren();
  $("dialogTitle").textContent = title;
  $("dialogError").hidden = true;
  if (!dialog.open) dialog.showModal();
  return modalRequest;
}
function codebox(title, text) {
  return add(el("details"), el("summary",title), el("pre",text));
}
async function api(op, args = {}) {
  let r;
  try {
    r = await fetch("/api", {method:"POST", headers:{
      "Content-Type":"application/json", "X-ForkFEM":"dashboard"
    }, body:JSON.stringify({op, args})});
  } catch {
    throw Error(t("无法连接 Harness，请确认服务仍在运行。","Cannot reach Harness. Check the local server."));
  }
  const obj = await r.json();
  if (!r.ok) throw Error(obj.error || "HTTP " + r.status);
  return obj;
}
function status(s) { return el("span",stateName(s),"pill "+s); }
function metricList(items) {
  const list = el("div",null,"metrics");
  for (const [key,value] of items) list.append(add(el("div"),el("small",key),el("b",value)));
  return list;
}
function guide() {
  showModal(t("本机工作流","Local workflow"));
  body.append(
    el("h3",t("1　管理队列","1   Manage the queue")),
    el("p",t("网页默认只读。启用管理后，可提交、暂挂和取消排队任务，也可以申请在下一次采样时暂停运行中的任务。",
      "Read-only by default. Enable management to submit, hold, release or cancel queued jobs, or request a pause at the next sample.")),
    el("pre","python -m forkfem harness --manage --qwen"),
    el("h3",t("2　从另一个终端执行","2   Use a separate terminal")),
    el("p",t("在同一目录启动工作进程。每次最多领取一个符合条件的任务，按优先级及等待时间选择。自定义队列请给两条命令加上相同的 --root 路径。",
      "Run a worker in the same directory. It takes one eligible job by priority and wait time. For a custom queue pass the same --root to both commands.")),
    el("pre",workerCommand()),
    el("h3",t("3　比较分支","3   Compare branches")),
    el("p",t("选中已完成或已暂停的任务，创建两个不同速度增量的分支。两者都完成且采样步相同时可对比，原任务保持不变。",
      "Select a completed or paused job. Fork it twice with different velocity increments on the same sample grid. Compare after both finish. The original remains unchanged.")),
    el("h3",t("4　本地 Qwen","4   Local Qwen")),
    el("p",t("已有示例可直接预览请求。模型和 Ollama 需自行部署，点击发送后才调用本机服务。请先确认推理资源可用，并且 Ollama 只使用本地模型。",
      "Preview the request on the bundled recording. Install Ollama and a local model separately. Check resources and local-only operation before sending.")),
    el("h3",t("5　落球冲击","5   Ball impact")),
    el("p",t("在另一终端单独运行案例，再点击「落球冲击」查看时程。两个命令使用同一 --root 目录。冲击报告只读，不支持分支。",
      "Run the example in another terminal, then choose Ball impact to inspect the history. Use the same --root directory. Impact reports are read-only and cannot be forked.")),
    el("pre","python -m forkfem impact")
  );
}
function workerCommand() {
  return "python -m forkfem worker --backend " + cfg.backend + " --limit 1";
}
async function refresh() {
  const req = ++queueRequest;
  const data = await api("jobs",{page, state:$("state").value, search:$("search").value});
  if (req !== queueRequest) return;
  if (page && page * cfg.page_size >= data.total) { page = 0; return refresh(); }
  $("online").classList.remove("off");
  $("online").textContent = t("本机已连接","Connected locally");
  const c = data.counts;
  const counters = [
    [t("全部","Total"),Object.values(c).reduce((a,b)=>a+b,0)],
    [t("运行中","Running"),(c.RUNNING || 0)+(c.PAUSING || 0)],
    [t("排队中","Queued"),c.QUEUED || 0]
  ];
  $("counts").replaceChildren(...counters.map(([label,n]) => add(el("div"),el("strong",n),el("small",label))));
  const list = $("jobs");
  const y = list.scrollTop;
  const focusId = list.contains(document.activeElement) ? document.activeElement.dataset.id : null;
  list.replaceChildren();
  for (const job of data.jobs) {
    const item = button(null,()=>openJob(job.id,true),"job");
    item.dataset.id = job.id;
    item.setAttribute("aria-current",String(job.id === selected));
    const title = job.request_key || short(job.id);
    const progress = job.step+" / "+(job.start + job.steps);
    const info = [backendName(job.backend),modeName(job.mode),progress,"P"+job.priority].join("  ·  ");
    item.title = title + "  " + job.id;
    item.append(add(el("div",null,"row"),el("b",(job.parent ? "↳ " : "")+title),status(job.status)),el("small",info));
    list.append(item);
    if (job.id === focusId) item.focus({preventScroll:true});
    if (job.id === selected && activeState && activeState !== job.status+"-"+job.step) {
      openJob(selected).catch(report);
    }
  }
  list.scrollTop = y;
  if (!data.jobs.length) {
    const filtered = Boolean($("search").value || $("state").value);
    const box = el("div",null,"empty");
    const stack = svg("svg",{width:66,height:50,viewBox:"0 0 66 50","aria-hidden":"true"});
    for (let i=2;i>=0;i--) stack.append(svg("path",{
      d:"M6 "+(16+i*8)+"l27 -13 27 13 -27 13Z",fill:i===0?"#e6efff":"white",
      stroke:i===0?"#5983d9":"#9fb6dc","stroke-width":1.6,"stroke-linejoin":"round"
    }));
    box.append(stack,el("b", filtered ? t("没有匹配的任务","No matching jobs") : t("当前队列为空","The queue is empty")),
      el("p", filtered ? t("换一个关键词或状态。","Try a different key or status.") :
        t("可以先查看分支示例，或新建任务。示例不会加入队列。",
          "Explore the recorded branches or create a job. The recording stays outside your queue.")));
    list.append(box);
  }
  $("pages").hidden = data.total <= cfg.page_size;
  $("page").textContent = (page+1)+" / "+Math.ceil(data.total/cfg.page_size);
  $("prev").disabled = page === 0;
  $("next").disabled = (page+1)*cfg.page_size >= data.total;
}
function badgeRow(label,more) {
  return add(el("div",null,"eyebrow"),el("span",label,"pill"),el("span",more));
}
function csv(steps, curves) {
  const rows = [["step",...curves.map((c,i)=>"ABC"[i]+"_tip_mm")].join(",")];
  steps.forEach((s,i)=>rows.push([s,...curves.map(c=>c[i])].join(",")));
  downloadCsv(selected ? short(selected) : "recording",rows);
}
function downloadCsv(name, rows) {
  const a = el("a");
  const url = URL.createObjectURL(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}));
  a.download = "forkfem-"+name+".csv";
  a.href = url; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}
function svg(tag, attrs, text) {
  const s = document.createElementNS("http://www.w3.org/2000/svg",tag);
  for (const [k,v] of Object.entries(attrs)) s.setAttribute(k,String(v));
  if (text != null) s.textContent = text;
  return s;
}
function plot(container, steps, curves, cut = null, impact = null) {
  if (chart) chart.disconnect();
  const title = impact ? impact.title : t("测点位移时程，单位毫米","Sensor displacement by step in mm");
  const drawing = svg("svg",{class:"plot",role:"img","aria-label":title});
  const slider = el("input",null,"cursor");
  slider.type="range"; slider.min=0; slider.max=steps.length-1;
  slider.value = impact ? impact.index : steps.length-1;
  slider.setAttribute("aria-label",t("查看采样步","Inspect sample step"));
  const readout = el("div",null,"readout");
  const colors = ["#2458d9","#008575","#ce641b","#834ab5","#ad376a"];
  const a = steps[0], b = steps.at(-1);
  const values = curves.flat();
  const maxAbs = Math.max(Math.abs(Math.min(...values)),Math.abs(Math.max(...values))) || 1;
  const magnitude = Math.pow(10,Math.floor(Math.log10(maxAbs)));
  const limit = Math.ceil(maxAbs / magnitude * 2) * magnitude / 2;
  const low = impact && Math.min(...values)>=0 ? 0 : -limit;
  let hover;
  const draw = () => {
    const w = drawing.clientWidth, h = drawing.clientHeight;
    if (!w || !h) return;
    const l=impact?66:54, r=w-12, top=29, bottom=h-28;
    const x = step => l+(r-l)*(step-a)/(b-a);
    const y = value => top+(bottom-top)*(limit-value)/(limit-low);
    drawing.setAttribute("viewBox",[0,0,w,h].join(" "));
    drawing.replaceChildren();
    const line = (x1,y1,x2,y2,stroke,dash="")=>svg("line",{x1,y1,x2,y2,stroke,"stroke-dasharray":dash});
    const text = (xx,yy,value,anchor="middle")=>svg("text",{x:xx,y:yy,"text-anchor":anchor},value);
    for(let i=0;i<=4;i++){
      const v=low+i*(limit-low)/4, yy=y(v);
      drawing.append(line(l,yy,r,yy,v===0?"#aabbd0":"#e0e7f1"),
        text(l-9,yy+4,Math.abs(v)>0 && Math.abs(v)<.001 ? v.toExponential(1) : Number(v.toPrecision(4)),"end"));
    }
    const n = Math.min(impact?6:b-a, w < 500 ? 3 : 6);
    for(let i=0;i<=n;i++){
      const value = a+(b-a)*i/n, step = impact ? value : Math.round(value);
      const tick = impact ? Number(step.toPrecision(w<500 ? 3 : 5)) : step;
      drawing.append(text(x(step),h-6,tick,i===n?"end":i===0?"start":"middle"));
    }
    if(cut!==null) {
      const right = impact && cut>(a+b)/2;
      const label = impact ? t("分离","Separation") : t("分支起点 · ","Fork · ")+cut;
      drawing.append(line(x(cut),top-5,x(cut),bottom,"#859bb8","4 4"),
        text(x(cut)+(right?-3:3),16,label,right?"end":"start"));
    }
    curves.forEach((c,i)=>{
      drawing.append(svg("polyline",{
        points:c.map((v,j)=>x(steps[j])+","+y(v)).join(" "),fill:"none",stroke:colors[i],
        "stroke-width":2.35,"stroke-linejoin":"round","stroke-linecap":"round"
      }));
    });
    const cursor = svg("g",{}); drawing.append(cursor);
    function select(index) {
      const xx = x(steps[index]);
      slider.value=index;
      cursor.replaceChildren(line(xx,top,xx,bottom,"#7b8ba1","3 3"));
      const sample = impact ? Number(steps[index].toPrecision(5))+" µs" :
        t("第 "+steps[index]+" 步","Step "+steps[index]);
      readout.replaceChildren(el("span",sample));
      curves.forEach((c,i)=>{
        cursor.append(svg("circle",{cx:xx,cy:y(c[index]),r:4.2,fill:colors[i],stroke:"white","stroke-width":1.5}));
        const label = impact ? impact.labels[i] : "ABC"[i], unit = impact ? impact.unit : "mm";
        readout.append(el("span",label+"  "+c[index].toPrecision(4)+" "+unit,"abcde"[i]));
      });
    }
    hover = e=>{
      const goal = a+(b-a)*(e.clientX-drawing.getBoundingClientRect().left-l)/(r-l);
      const index = steps.reduce((best,s,i)=>Math.abs(goal-s)<Math.abs(goal-steps[best])?i:best,0);
      select(index);
    };
    slider.oninput = ()=>select(Number(slider.value));
    select(Number(slider.value));
  };
  drawing.onpointermove=e=>{if(hover && e.pointerType==="mouse") hover(e);};
  drawing.onclick=e=>{if(hover) hover(e);};
  container.append(drawing,slider,readout);
  chart = new ResizeObserver(draw); chart.observe(drawing);
  draw();
}
function clearView() {
  if (chart) chart.disconnect();
  chart = null;
  $("error").hidden = true;
  workspace.replaceChildren();
}
function markSelected(uid) {
  selected = uid;
  activeState = null;
  document.querySelectorAll(".job").forEach(b=>b.setAttribute("aria-current",String(b.dataset.id===uid)));
}
function scrollIfSmall() {
  if (innerWidth<=780) workspace.scrollIntoView({block:"start"});
}
function drawResults(target,{labels,peaks,kicks,steps,curves,cut,note,ids,meta}) {
  const legend = el("div",null,"legend");
  labels.forEach((label,i)=>{
    const delta = (kicks[i]>0?"+":"")+Number(kicks[i].toPrecision(4))+" m/s";
    legend.append(add(el("div",null,"series"),el("b","ABC"[i]+"  "+label),
      el("strong",Number(peaks[i].toPrecision(3)).toString()),el("small","mm"),el("div","Δv  "+delta,"caption")));
  });
  const actions = add(el("div",null,"tools"),
    button(t("导出 CSV","Export CSV"),()=>csv(steps,curves)),
    button(t("本地 Qwen 分析","Local Qwen"),()=>preview(ids),"primary"));
  target.append(el("div",t("采样位移绝对峰值","Sampled peak absolute displacement"),"sub"),legend,
    add(el("div",null,"row"),el("b",t("测点位移 / mm","Sensor displacement / mm")),el("small",t("横轴为计算步","Step number"))));
  plot(target,steps,curves,cut);
  target.append(el("div",note,"note"),el("div",meta,"sub"));
  return actions;
}
async function showSample(scroll=false) {
  const token = ++viewRequest;
  const s = await api("recording");
  if(token!==viewRequest) return;
  markSelected(null);
  clearView();
  const cut = s.checkpoint*s.stride;
  const heading = add(el("div"),badgeRow(t("已保存的示例","Recorded example"),
    modeName(s.mode)+"  ·  CUDA  ·  "+s.cells+" Hex8"),
    el("h2",t("同一断点，三条分支","Three branches from one checkpoint")));
  const row = add(el("div",null,"row"),heading);
  workspace.append(row);
  const note = s.restart_equal ? t("分支 B 没有施加干预。它与从头连续计算的结果在每个共同采样点逐字节一致。",
    "B adds no impulse. Its saved displacement and half-step velocity match the uninterrupted run byte for byte at each shared sample.") :
    t("重启一致性尚未确认。","Restart consistency has not been confirmed.");
  const meta = t("峰值统计区间","Peak window")+"  "+cut+" – "+s.steps+"  ·  "+
    t("采样间隔 ","Stride ")+s.stride+"  ·  "+t("最大相对能量漂移 ","Max relative energy drift ")+s.drift.toExponential(2);
  row.append(drawResults(workspace,{
    labels:[t("反向干预","Counter"),t("保持原状","Coast"),t("同向干预","Reinforce")],
    peaks:s.peaks_mm,kicks:s.kicks,steps:s.tip[0].map((_,i)=>i*s.stride),curves:s.tip,
    cut,note,ids:[],meta
  }));
  if (scroll) scrollIfSmall();
}
async function showImpact() {
  const token = ++viewRequest;
  const reports = await api("impacts");
  if (token!==viewRequest) return;
  markSelected(null);
  clearView();
  const heading = add(el("div",null,"row"),el("h2",t("金属板落球冲击","Ball impact on a metal plate")));
  workspace.append(heading);
  if (!reports.length) {
    workspace.append(el("p",t("暂无冲击报告。在另一终端使用相同的 --root 运行案例，再点「落球冲击」。",
      "No impact reports yet. Run the example in another terminal with the same --root and choose Ball impact again."),"note"),
      el("pre","python -m forkfem impact"));
    scrollIfSmall();
    return;
  }
  const picker = el("select"), target = el("div");
  picker.setAttribute("aria-label",t("冲击报告，最新在前","Impact report, newest first"));
  for (const item of reports) {
    const stamp = new Date(item.modified*1000).toLocaleString(cn?"zh-CN":"en-GB");
    picker.add(new Option(stamp+"  ·  "+short(item.id),item.id));
  }
  heading.append(picker);
  workspace.append(target);
  async function load() {
    const request = ++fetching;
    $("error").hidden=true;
    if (chart) chart.disconnect();
    target.replaceChildren();
    const record = await api("impact",{id:picker.value});
    if (target.isConnected && request===fetching) drawImpact(target,record);
  }
  picker.onchange=()=>load().catch(report);
  await load();
  if (target.isConnected) scrollIfSmall();
}
function drawImpact(target,record) {
  const {model:m,history:h,summary:s,id}=record;
  const fmt = value => Number(value.toPrecision(4));
  const exportReport = () => {
    const keys = Object.keys(h);
    const rows = h.time_s.map((_,i)=>keys.map(key=>h[key][i]).join(","));
    downloadCsv("impact-"+short(id),[keys.join(","),...rows]);
  };
  const info = [backendName(record.backend),m.cells.join(" × ")+" Hex8",
    fmt(m.size_m[2]*1000)+" mm",fmt(m.mass_kg*1000)+" g",fmt(m.speed_m_s)+" m/s"].join("  ·  ");
  target.append(el("div",info,"sub"),metricList([
    [t("采样峰值力","Sampled peak force"),fmt(s.peak_force_n)+" N"],
    [t("板中心位移绝对峰值","Peak |centre motion|"),fmt(s.peak_center_m*1e6)+" µm"],
    [t("首次观察到分离","First separation observed"),s.separated?fmt(s.first_separation_s*1e6)+" µs":t("未观察到","Not observed")],
    [t("球的末速度","Final ball velocity"),fmt(s.final_ball_m_s)+" m/s"],
    [t("最大相对能量漂移","Max relative energy drift"),s.max_relative_energy_drift.toExponential(2)],
    [t("最大相对动量误差","Max relative momentum error"),s.max_relative_momentum_error.toExponential(2)],
    [t("时间步","Time step"),fmt(record.dt_s*1e6)+" µs"],
    [t("样本数","Samples"),h.time_s.length]
  ]));
  const center=t("板中心","Plate centre"), ball=t("球","Ball"), force=t("接触力","Contact force");
  const views = [
    [force,"N",1,["force_n"],[force]],
    [t("板中心位移","Plate centre displacement"),"µm",1e6,["center_m"],[center]],
    [t("球与板位移","Ball and plate displacement"),"µm",1e6,["ball_m","center_m"],[ball,center]],
    [t("球速度","Ball velocity"),"m/s",1,["ball_m_s"],[ball]],
    [t("压入量","Indentation"),"µm",1e6,["overlap_m"],[t("压入量","Indentation")]],
    [t("能量","Energy"),"µJ",1e6,["total_j","ball_kinetic_j","plate_kinetic_j","strain_j","contact_j"],
      [t("总能量","Total"),t("球动能","Ball KE"),t("板动能","Plate KE"),t("应变能","Strain"),t("接触能","Contact")]]
  ];
  const menu=el("select"), graph=el("div"), time=h.time_s.map(v=>v*1e6);
  menu.setAttribute("aria-label",t("选择显示量","Plot quantity"));
  views.forEach(([name,unit],i)=>menu.add(new Option(name+" / "+unit,i)));
  menu.onchange=()=>{
    const [title,unit,scale,keys,labels]=views[menu.value];
    const index = graph.querySelector("input")?.value ?? h.force_n.indexOf(s.peak_force_n);
    graph.replaceChildren();
    const separation = s.separated ? s.first_separation_s*1e6 : null;
    plot(graph,time,keys.map(key=>h[key].map(v=>v*scale)),separation,{title,labels,unit,index});
  };
  target.append(add(el("div",null,"row impact-controls"),menu,el("small",t("时间 / µs","Time / µs"))),graph,
    add(el("div",null,"actions"),button(t("导出 CSV","Export CSV"),exportReport),
      button(t("本地 Qwen 分析","Local Qwen"),()=>preview(null,id),"primary")),
    el("div",t("向上为正。接触力为球所受的力。曲线来自本地采样，可能遗漏峰值。此报告未封存，不能用于断点续算。",
      "Up is positive. Contact force acts on the ball. Sampling may miss peaks. This local report is unsealed and cannot be restarted."),"note"),
    codebox(t("报告编号、参数与采样","Report ID, parameters and sampling"),
      JSON.stringify({id,model:m,steps:record.steps,stride:record.stride,dt_s:record.dt_s},null,2)));
  menu.onchange();
}
async function change(action, job) {
  if (action==="cancel" && !confirm(t("确认取消排队任务 ","Cancel this waiting job ")+(job.request_key||short(job.id))+"?")) return;
  await api(action,{id:job.id});
  await openJob(job.id);
  await refresh();
}
async function openJob(id,scroll=false) {
  const token = ++viewRequest;
  const job = await api("job",{id});
  if(token!==viewRequest) return;
  markSelected(id);
  activeState = job.status+"-"+job.step;
  clearView();
  const spec=job.spec, model=spec.model;
  const title = add(el("div"),add(el("div",null,"eyebrow"),status(job.status),
    el("span",backendName(job.backend)+"  ·  "+modeName(model.mode)+"  ·  "+short(id))),
    el("h2",job.request_key||short(id)));
  const actions = el("div",null,"tools");
  const waiting = ["QUEUED","HELD"].includes(job.status);
  const saved = ["PAUSED","COMPLETED","REJECTED"].includes(job.status);
  const enabled = cfg.manage && job.backend===cfg.backend;
  if (enabled) {
    if (["RUNNING","QUEUED"].includes(job.status)) {
      actions.append(button(job.status==="RUNNING"?t("申请暂停","Request pause"):t("暂挂","Hold"),()=>change("pause",job)));
    }
    if (job.status==="HELD") actions.append(button(t("放回队列","Release"),()=>change("release",job)));
    if (waiting) actions.append(button(t("取消任务","Cancel job"),()=>change("cancel",job),"danger"));
    if (saved && job.status!=="REJECTED") actions.append(button(t("创建分支","Fork job"),()=>editJob(job),"primary"));
  }
  workspace.append(add(el("div",null,"row"),title,actions));
  if (!enabled) workspace.append(el("div",t("当前任务只读。修改队列需启用 --manage 并指定相同后端。",
    "This job is read-only. Use --manage with its backend to enable controls."),"sub"));
  const metrics = [
    [t("当前步 / 目标步","Step / target"), job.step+" / "+(spec.start+spec.steps)],
    [t("网格","Mesh"),model.cells.join(" × ")],
    [t("采样间隔","Sample stride"),spec.stride],
    [t("优先级","Priority"),job.priority+" / 9"],
    [t("速度增量","Velocity increment"), Number(spec.kick_m_s.toPrecision(5))+" m/s"],
    [t("状态数据预算","State budget"),(spec.state_bytes/1048576).toFixed(2)+" MiB"],
    [t("设备槽","Slot"),job.slot||"—"],[t("创建时间","Created"), new Date(job.created*1000).toLocaleString(cn?"zh-CN":"en-GB")]
  ];
  workspace.append(metricList(metrics));
  if (spec.parent) workspace.append(button(t("← 父任务 ","← Parent ")+short(spec.parent),()=>openJob(spec.parent),"link"));
  workspace.append(codebox(t("任务编号、参数与来源","Job ID, parameters and provenance"),
    JSON.stringify({id,receipt:job.receipt,spec},null,2)));
  if (job.error) workspace.append(el("div",job.error,"warn"));
  if (job.status==="QUEUED") workspace.append(el("div",t("等待独立工作进程领取。网页不会启动求解。","Waiting for a worker. The dashboard never starts a solve."),"note"),
    el("pre","python -m forkfem worker --backend "+job.backend+" --limit 1"),
    el("small",t("自定义目录需追加相同的 --root。","For custom roots append the same --root.")));
  if (saved) {
    const controls=el("div",null,"actions");
    const target=el("div");
    controls.append(button(t("复核并查看曲线","Review and plot"),()=>inspect(job,null,target)));
    if(job.siblings.length){
      const choices = el("select");
      choices.setAttribute("aria-label",t("同源分支","Sibling branch"));
      for (const s of job.siblings) choices.add(new Option(s.key||short(s.id),s.id));
      controls.append(choices,button(t("比较分支","Compare branches"),()=>inspect(job,choices.value,target)));
    }
    workspace.append(controls,target);
  }
  if (scroll) scrollIfSmall();
}
async function inspect(job,right,target) {
  const token=++fetching;
  const ids = right?[job.id,right]:[job.id];
  const response = right ? await api("compare",{left:job.id,right}) : await api("curve",{id:job.id});
  const curves = right ? response.curves : [response];
  const other = right ? await api("job",{id:right}) : null;
  if (!target.isConnected || token!==fetching) return;
  target.replaceChildren();
  const heading=add(el("div",null,"row"),el("h3",right?t("分支对比","Branch comparison"):t("记录复核","Record review")));
  const labelRows = other ? [job,other] : [job];
  const note=right ? (response.result.selected===null ? t("两个采样峰值在容差内相同。","These peaks are tied within tolerance.") :
    t("采样位移绝对峰值较小的分支为 ","Lower sampled peak absolute displacement in ")+(response.result.selected===job.id?"A":"B")) :
    t("文件及断点来源已复核。数值检查 ","Record and ancestry checked. Numerics  ")+curves[0].review.numerics;
  target.append(heading);
  const tools=drawResults(target,{
    labels:labelRows.map(r=>r.request_key||short(r.id)),
    peaks:curves.map(c=>c.review.sampled_peak_tip_m*1000),
    kicks:labelRows.map(r=>r.spec.kick_m_s),steps:curves[0].steps,
    curves:curves.map(c=>c.tip_mm),cut:null,note,ids,
    meta:t("本次仅读取保存的状态，未重跑求解。","Saved states only. No solve or CPU replay was run.")
  });
  if(job.status==="REJECTED") tools.lastElementChild.remove();
  heading.append(tools);
  target.append(codebox(t("数值检查明细","Numerical diagnostics"),JSON.stringify(curves.map(c=>c.review),null,2)));
}
function field(form,name,label,value,limits,options) {
  const input = el(options?"select":"input");
  input.name=name; input.required=true;
  if (options) for(const [v,label] of options) input.add(new Option(label,v));
  else if (limits) {
    input.type="number";
    [input.min,input.max,input.step]=limits;
  } else {
    input.maxLength=80; input.pattern="[A-Za-z0-9._\\-]{1,80}";
  }
  input.value=value;
  form.append(add(el("label"),label,input));
  return input;
}
function editJob(parent=null) {
  const modal = showModal(parent?t("从断点创建分支","Fork checkpoint"):t("新建任务","New job"));
  if (parent) {
    body.append(el("p",t("沿用父任务的模型与后端。速度增量为零时直接续算。","Keep the parent model and backend. A zero increment continues it unchanged.")),
      el("pre",short(parent.id)+"  ·  "+backendName(parent.backend)+"  ·  "+t("断点 ","Step ")+parent.step));
  } else {
    body.append(el("p",t("单端固支线弹性梁。提交只会加入本机队列。","A linear elastic cantilever. Submitting only queues a job."),"sub"));
  }
  const form=el("form");
  const key=field(form,"key",t("任务名（英文、数字或 . _ -）","Job key (letters, digits, . _ -)"),
    (parent?"branch-":"beam-")+short(crypto.randomUUID()));
  const enabled = cfg.manage && (!parent || parent.backend===cfg.backend);
  if (parent) field(form,"kick",t("速度增量 / m/s","Velocity increment / m/s"),0,[-100,100,"any"]);
  else field(form,"mode",t("激励","Excitation"),"bend",null,["bend","twist","axial"].map(m=>[m,modeName(m)]));
  field(form,"steps",t("新增计算步","Additional steps"),parent?640:160,[1,20000,1]);
  field(form,"stride",t("采样间隔 / 步","Sample stride / steps"),16,[1,256,1]);
  field(form,"priority",t("优先级（9 最高）","Priority (9 is highest)"),5,[0,9,1]);
  if (!parent) field(form,"speed",t("初始速度 / m/s","Initial speed / m/s"),0.85,[-100,100,"any"]);
  const area=el("div",null,"full");
  const args=()=>{
    const d=Object.fromEntries(new FormData(form));
    const common={steps:+d.steps,stride:+d.stride,priority:+d.priority};
    return parent?{...common,parent:parent.id,kick_m_s:+d.kick}:
      {...common,backend:cfg.backend,model:{mode:d.mode,speed_m_s:+d.speed}};
  };
  form.oninput = ()=>{ area.replaceChildren(); $("dialogError").hidden=true; };
  const actions = el("div",null,"full actions");
  if (!parent) actions.append(button(t("预估资源","Preview plan"),async()=>{
    if (!form.reportValidity()) return;
    const request=args();
    const plan=await api("plan",request);
    if(JSON.stringify(request)!==JSON.stringify(args())) return;
    area.replaceChildren(metricList([
      [t("网格","Mesh"),plan.cells+" Hex8"],[t("节点","Nodes"),plan.nodes],
      [t("时间步","Time step"),plan.dt_s.toExponential(3)+" s"],
      [t("采样","Samples"),plan.frames],[t("状态数据","State data"),(plan.sample_bytes/1048576).toFixed(2)+" MiB"],
      [t("后端","Backend"),backendName(plan.backend)]
    ]));
  }));
  const submit=el("button",t("加入队列","Add to queue")+" · "+backendName(cfg.backend),"primary");
  submit.type="submit";
  if (enabled) actions.append(submit);
  form.append(area,actions);
  if (!enabled) form.append(el("small",t("当前仅可预览。重启 Harness 时添加 --manage 可编辑队列。",
    "Preview only. Restart Harness with --manage for queue controls."),"full"));
  body.append(form);
  form.onsubmit=async e=>{
    e.preventDefault();
    if(!enabled || submit.disabled || !form.reportValidity()) return;
    submit.disabled=true;
    try {
      const res=await api(parent?"fork":"submit",{...args(),key:key.value});
      if(modal===modalRequest) {
        dialog.close(); $("search").value=""; $("state").value=""; page=0;
        await openJob(res.id,true);
      }
      await refresh();
    } catch (e) { report(e); }
    finally { submit.disabled=false; }
  };
}
async function preview(ids,impactId=null) {
  const modal=showModal(t("本地 Qwen 分析","Local Qwen analysis"));
  const params={...(impactId?{impact_id:impactId}:{ids}),lang:cn?"zh":"en"};
  body.append(el("p",t("正在读取指标…","Preparing measurements…")));
  const result=await api("preview",params);
  if(modal!==modalRequest) return;
  const data=JSON.parse(result.payload.messages[1].content);
  body.replaceChildren(el("p",t("只发送下方指标和固定指令。模型只能返回文字，无法修改队列或执行计算。",
    "Only these metrics and fixed instructions are sent. The model can return text only. It cannot control the queue or run a solve.")));
  body.append(el("pre",JSON.stringify(data,null,2)),
    codebox(t("查看完整请求","Inspect complete request"),JSON.stringify(result.payload,null,2)));
  if (!cfg.model) {
    body.append(el("p",t("当前仅预览。启用本地服务后，用以下参数重启 Harness。","Preview only. Start your local Ollama service, then restart Harness with this option.")),
      el("pre","python -m forkfem harness"+(cfg.manage?" --manage":"")+" --qwen --backend "+cfg.backend));
    return;
  }
  const location="127.0.0.1:"+cfg.ollama_port;
  body.append(el("p",cfg.model+"  ·  "+location+"  ·  Ollama","sub"));
  const send=button(t("发送给本机 Qwen","Send to local Qwen"),async()=>{
    $("dialogError").hidden=true;
    const previous=send.textContent;
    send.textContent=t("等待本机模型…","Waiting for Ollama…");
    try {
      const response=await api("analyze",{...params,digest:result.digest});
      if (modal!==modalRequest || !dialog.open) return;
      const answer=el("div",response.text,"answer");
      body.append(el("h3",t("模型解读 · 请复核","Model commentary · verify independently")),answer);
      send.remove(); answer.scrollIntoView({block:"nearest"});
    } catch(e) {
      if (modal===modalRequest && dialog.open) report(e);
    } finally { send.textContent=previous; }
  },"primary");
  body.append(send);
}
async function init() {
  document.documentElement.lang=cn?"zh-CN":"en";
  document.querySelectorAll("[data-t]").forEach(node=>{node.textContent=t(...node.dataset.t.split("|"));});
  $("lang").textContent=t("English","中文");
  $("lang").onclick=()=>{location.hash=cn?"en":"zh"; location.reload();};
  $("search").placeholder=t("任务名称或编号","Search key or ID");
  $("close").onclick=()=>dialog.close();
  dialog.onclose=()=>{modalRequest++;};
  cfg=await api("settings");
  $("policy").textContent=[
    cfg.manage?t("可管理队列","Queue controls"):t("只读模式","Read only"),
    backendName(cfg.backend),t("CPU 槽位 ","CPU slots ")+cfg.cpu_slots,
    cfg.model || t("Qwen 仅预览","Qwen preview")
  ].join("    ·    ");
  $("credit").textContent="ForkFEM "+cfg.version+"    ·    Carxuan1    ·    GPL-3.0-only";
  $("state").add(new Option(t("全部状态","All states"),""));
  for(const state of cfg.states) $("state").add(new Option(stateName(state),state));
  $("worker").append(el("b",t("独立工作进程","Separate worker")),el("code",workerCommand()),
    document.createTextNode(t("在另一终端执行。自定义队列需指定相同的 --root。","Run in another terminal. Use the same --root for a custom queue.")));
  if (!cfg.manage) $("new").textContent=t("预估资源","Preview plan");
  $("new").onclick=()=>editJob();
  $("help").onclick=guide;
  $("sample").onclick=()=>showSample(true).catch(report);
  $("impact").onclick=()=>showImpact().catch(report);
  $("search").oninput=()=>{
    clearTimeout(timer); page=0;
    timer=setTimeout(()=>refresh().catch(report),180);
  };
  $("state").onchange=()=>{page=0; refresh().catch(report);};
  $("prev").onclick=()=>{page=Math.max(0,page-1); refresh().catch(report);};
  $("next").onclick=()=>{page++; refresh().catch(report);};
  $("refresh").onclick=async()=>{
    $("error").hidden=true;
    try { if(selected) await openJob(selected); await refresh(); }
    catch(e){report(e);}
  };
  await showSample();
  await refresh();
  setInterval(async()=>{
    if (document.hidden || dialog.open ) return;
    try { await refresh(); }
    catch {
      $("online").classList.add("off");
      $("online").textContent=t("连接中断","Disconnected");
    }
  },4000);
}
init().catch(report);
