"use strict";
const $ = id => document.getElementById(id);
const show = (id, on) => { $(id).hidden = !on; };
const label = (id, value) => { $(id).textContent = value; };
function node(tag, value) {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  return el;
}
const json = value => JSON.stringify(value, null, 2);
const number = n => Number(n).toLocaleString("en-US");
const q = new URLSearchParams(location.search);
const envNames = {libero_classic: "LIBERO Classic", libero_pro: "LIBERO Pro", robocasa365: "RoboCasa", behavior_1k: "BEHAVIOR"};
const env = r => r.task.split("/")[0];
const sensor = r => r.profile === "robot_rgbd" ? "RGB-D" : "RGB";
const long = r => /@(service|restock)$/.test(r.task);
const parent = r => ["libero_classic/libero_goal/8", "robocasa365/CloseDrawer"].includes(r.task);
const filters = {all: "全部", long: "长任务", parent: "普通对照",
  strict: "严格入选的长任务", screened: "交付子集", feedback: "有异常反馈的轨迹"};
function matches(r, key) {
  if (key === "screened") return r.screened === true;
  if (key === "feedback") return Boolean(r.after_failure?.length);
  if (key === "strict") return r.strict === true;
  return key === "all" || (key === "long" ? long(r) : parent(r));
}
function qualification(r) {
  if (!r.strict) return "仅供复盘 · 双轨已完成，未进入严格训练子集。详见本机筛选记录。";
  if (r.screened === false) {
    return "仅供复盘 · 双轨通过严格验收。另有工作板或场景接触记录，未进入交付子集。";
  }
  if (r.screened && r.task.endsWith("@restock")) {
    return "交付子集 · 双轨严格入选。控制时刻未记录机械臂或夹爪碰到工作板及场景设施。未筛除与其他罐子的接触。";
  }
  if (r.screened) return "交付子集 · 双轨严格入选。LIBERO 仅检查十倍门槛、原生回放和终态保持，不含厨房接触筛查。";
  return "严格入选 · 双轨通过十倍检查、原生回放和终态保持";
}
const initialDecision = r => mode === "feedback" ? r.after_failure[0] : 0;
const cameraNames = {agentview:"桌面相机", robot0_eye_in_hand:"腕部相机",
  robot0_agentview_left:"左侧相机", robot0_agentview_right:"右侧相机"};
const roles = {agent: "上层决策", skill: "技能内部", controller: "控制器内部"};
const axes = {
  "libero.normalized_delta7/v1": ["dx","dy","dz","rx","ry","rz","gripper"],
  "libero_pro.osc_pose_delta.v1": ["dx","dy","dz","rx","ry","rz","gripper"],
  "robocasa365.pandaomron.normalized12.v1": ["arm_dx","arm_dy","arm_dz","arm_rx","arm_ry","arm_rz","gripper","base_forward","base_lateral","base_yaw","torso","base_mode"]
};
let collection = q.get("set") === "long" ? "long" : "latest";
let mode = Object.hasOwn(filters, q.get("filter")) ? q.get("filter") : "all";
let index, record, data, activeRequest, seriesStart, seriesEnd, step;
let turn = 0;
let frameMode = "followFrame";
let frameUpdate = 0;
let playing = 0;
const route = () => (collection === "long" ? "/long" : "") + "/v1/";
const cohortName = () => index.archived ? "归档样本" : index.reference ? "历史对照" :
  index.cohort === "development" ? "开发回归" :
  index.cohort === "fixed" ? "固定测试集" : "当前版本";
const expert = () => data.actor === "expert";
function saveLink() {
  const link = new URLSearchParams({set:collection, id:record.id, turn:String(turn), filter:mode});
  if (!expert() && step != null) link.set("step", step);
  history.replaceState(null, "", "?" + link);
}
function status(message) {
  label("status", message);
  show("status", Boolean(message));
  show("detail", !message);
}
async function get(path, isExpert = false) {
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  const res = await fetch(route() + path, {
    headers: isExpert ? {"X-RUA-View":"expert"} : {}, signal:request.signal
  });
  if (!res.ok) throw new Error("读取失败 " + res.status + " · 请检查快照与数据目录");
  const result = await res.json();
  request.signal.throwIfAborted();
  return result;
}
function error(e) {
  if (e.name !== "AbortError") status(e.message);
}
function item(r) {
  const b = node("button");
  b.dataset.id = r.id;
  b.setAttribute("aria-current", String(r.id === record?.id));
  const info = node("small", (envNames[env(r)] || env(r)) + " · " + sensor(r));
  if (long(r) || parent(r)) {
    const tag = r.screened === true ? "长任务 · 交付" : r.screened === false ? "长任务 · 复盘" :
      r.strict === true ? "长任务 · 入选" : r.strict === false ? "长任务 · 复盘" : long(r) ? "长任务" : "普通对照";
    info.append(node("em", tag));
  }
  if (r.after_failure?.length) info.append(node("mark","有异常反馈"));
  const meta = node("small", index.archived ? "样本 #" + r.public_index : "Seed " + r.seed);
  meta.append(node("span", (index.archived ? "" : "槽位 " + Number(r.slot) + " · ") + number(r.steps) + " 步"));
  b.append(info, node("strong", r.task.split("/").slice(1).join("/")), meta);
  b.onclick = () => select(r, false, r.after_failure?.[0] ?? 0);
  return b;
}
function revealSelection() {
  // Deep links and reopening the mobile drawer should show the current row
  // without disturbing the camera or the reader's position in the main pane.
  const items = $("items");
  const selected = items.querySelector('[aria-current="true"]');
  if (!selected || !items.clientHeight) return;
  const box = items.getBoundingClientRect(), row = selected.getBoundingClientRect();
  if (row.top < box.top || row.bottom > box.bottom) {
    items.scrollTop += row.top - box.top - (box.height - row.height) / 2;
  }
}
function filter() {
  if (!index) return [];
  const query = $("query").value.toLowerCase().trim();
  const base = index.records.filter(r =>
    (!$("env").value || env(r) === $("env").value) &&
    (!$("sensor").value || r.profile === $("sensor").value) &&
    [r.task, r.seed, r.instruction, r.slot, envNames[env(r)]].join(" ").toLowerCase().includes(query));
  show("strict", index.records.some(r => Object.hasOwn(r, "strict")));
  show("screened", index.records.some(r => Object.hasOwn(r, "screened")));
  show("feedback", index.records.some(r => matches(r,"feedback")));
  for (const [id,title] of Object.entries(filters)) {
    const count = base.filter(r => matches(r,id)).length;
    $(id).setAttribute("aria-pressed", String(mode === id));
    label(id, title + " " + count);
  }
  const list = base.filter(r => matches(r,mode)).sort((a,b) =>
    Number(long(b)) - Number(long(a)) || a.task.localeCompare(b.task) ||
    b.profile.localeCompare(a.profile) || a.slot.localeCompare(b.slot));
  label("total", list.length + " / " + index.records.length);
  $("items").replaceChildren(...list.map(item));
  revealSelection();
  if (!list.length) {
    const historic = mode === "long" && !index.reference && !index.records.some(long) && index.hasReference;
    $("items").append(node("p", historic ? "当前快照还没有通过验收的长任务。可从顶部切换到历史长任务与对照。" : "没有匹配的轨迹。"));
  }
  return list;
}
async function load(id, nextTurn, at) {
  try {
    pause();
    status("正在读取训练包索引…");
    record = data = index = null;
    $("items").replaceChildren();
    $("collection").value = collection;
    index = await get("index");
    $("archive").disabled = !index.hasReference;
    if (!index.reference) $("collection").options[0].text = cohortName() + " · 双轨样本";
    label("version", cohortName() + "  ·  " + (index.reference || index.archived ? index.snapshot : index.wheel).slice(0,8));
    label("totals", index.records.length + " 对成功样本" +
      (index.archived ? "" : " · " + index.attempts + " 个已核验尝试") +
      (index.omitted ? " · 另有 " + index.omitted + " 批未验收" : ""));
    const envs = Array.from(new Set(index.records.map(env))).sort();
    $("env").replaceChildren(new Option("全部环境",""), ...envs.map(key => new Option(envNames[key] || key, key)));
    $("query").value = $("sensor").value = "";
    const list = filter();
    const chosen = id ? list.find(r => r.id === id) : list[0];
    if (id && !chosen) return status("当前目录未找到链接指定的轨迹，请在目录中重新选择。");
    if (!chosen) return status("当前筛选下没有样本。请在目录选择其他筛选条件。");
    const selectedTurn = id === chosen.id && (nextTurn != null || at != null) ?
      nextTurn ?? null : initialDecision(chosen);
    await select(chosen, false, selectedTurn, id === chosen.id ? at : undefined);
  } catch(e) { error(e); }
}
function roleSummary() {
  const list = expert() ? data.target.calls.map(c => ({...c,caller:"teacher"})) : data.calls;
  const groups = [];
  for (const role of (expert() ? ["teacher"] : [...new Set(list.map(c => c.caller))])) {
    const counts = new Map();
    for (const c of list) {
      if (c.caller === role) counts.set(c.tool, (counts.get(c.tool) || 0) + 1);
    }
    const part = node("span");
    part.append(node("b", roles[role] || (role === "teacher" ? "专家计划" : role)));
    part.append([...counts].map(([k,n]) => k + " ×" + n).join(" · "));
    groups.push(part);
  }
  $("roles").replaceChildren(...groups);
  label("scopeName", expert() ? "专家计划中的操作" : "整条轨迹的调用分工");
}
async function select(r, isExpert = false, nextTurn = 0, at, keepSidebar = false) {
  try {
    pause();
    record = r;
    data = null;
    if (!keepSidebar) $("sidebar").classList.remove("open");
    document.querySelector("main").scrollTop = 0;
    for (const b of $("items").children) b.setAttribute("aria-current", String(b.dataset.id === r.id));
    revealSelection();
    status("正在校验并解码" + (isExpert ? "特权专家" : "视觉闭环") + "样本 · " + r.task + " …");
    data = await get(r.id + (isExpert ? "/expert" : "/student"), isExpert);
    if (isExpert !== expert() || data.actions.length !== (isExpert ? r.teacher_steps : r.steps)) {
      throw new Error("轨迹与本次索引不一致，请刷新数据");
    }
    if (!isExpert && nextTurn === null) {
      const owner = data.segments.find(s => s.start_step <= at && at < s.end_step);
      if (!Number.isInteger(at) || !owner) throw new Error("链接中的动作步号超出这条轨迹的范围。");
      turn = data.decisions.findIndex(d => d.id === owner.decision_id);
    } else {
      turn = nextTurn;
    }
    const name = long(r) ? "长任务" : parent(r) ? "普通对照" : "普通任务";
    label("identity", cohortName() + " / " + name + " / " + r.task + " · " + sensor(r) +
      (index.archived ? " · 样本 #" + r.public_index : " · 槽位 " + Number(r.slot) + " · Seed " + r.seed));
    label("title", r.instruction);
    show("qualification", Object.hasOwn(r, "strict"));
    $("qualification").dataset.ready = String(r.screened ?? r.strict);
    label("qualification", qualification(r));
    for (const id of ["student","expert"]) $(id).setAttribute("aria-pressed", String(data.actor === id));
    show("dashboard", !isExpert && !index.archived);
    for (const id of ["cameras","frameBar","decisionBar","state","tools","after"]) show(id, !isExpert);
    show("privacy", isExpert);
    const meta = isExpert ? "1 个专家计划 · " + data.target.calls.length + " 次操作" :
      data.decisions.length + " 个决策 · " + data.segments.length + " 个控制段 · " + data.hz + " Hz";
    const prior = isExpert && r.teacher_attempt_steps > r.teacher_steps ? " · 含其他尝试共 " + number(r.teacher_attempt_steps) + " 步" : "";
    label("meta", meta + " · " + number(data.actions.length) + " 步" + prior);
    label("shape", data.actions[0].length + " 维");
    label("registry", isExpert ? "" : json(data.tools));
    const file = isExpert ? "private/" + r.group + "/" + r.teacher_file
      : "public/" + r.group + "/" + r.public_file;
    label("lineage", file + " · " + (isExpert ? "privileged" : data.contract) + " · 快照 " + index.snapshot.slice(0,16));
    for (const el of document.querySelectorAll("details")) el.open = false;
    roleSummary();
    status("");
    render(at);
  } catch(e) { error(e); }
}
function decisionButtons() {
  const d = data.decisions;
  const failed = data.calls.filter(c => c.caller === "agent" && c.outcome.result.status !== "success" &&
    c.outcome.result.reason !== "episode_boundary" && c.decision_id + 1 < d.length);
  $("alerts").replaceChildren(...failed.map(c => {
    const b = node("button", "决策 " + (c.decision_id + 1) + " · " + c.tool + " · " + (c.outcome.result.reason || c.outcome.result.status) + " → 查看决策 " + (c.decision_id + 2));
    b.onclick = () => { turn = c.decision_id + 1; render(); $("earlier").open = true; };
    return b;
  }));
  show("alerts", failed.length);
  label("turn", (turn + 1) + " / " + d.length);
  $("prev").disabled = turn === 0;
  $("next").disabled = turn === d.length - 1;
  $("turns").replaceChildren(...d.map((t,i) => {
    const b = node("button", i === turn ? (i + 1) + " · " + t.target.calls.map(c => c.tool).join(" + ") : i + 1);
    b.title = t.target.calls.map(c => c.tool).join(" + ") + " · step " + t.step;
    b.setAttribute("aria-pressed", String(i === turn));
    b.dataset.static = String(!data.segments.some(s => s.decision_id === t.id));
    b.onclick = () => { turn = i; render(); };
    return b;
  }));
}
function child(call) {
  const detail = node("details");
  const end = call.outcome.end_step;
  const span = end === call.start_step ? "无动作" : "[" + call.start_step + ", " + end + ")";
  detail.append(node("summary", (roles[call.caller] || call.caller) + " · " + call.tool + " · " + span + " · " + call.outcome.result.status));
  detail.append(node("pre",json(call)));
  return detail;
}
function cameraFrame() {
  cancelAnimationFrame(frameUpdate);
  if (!data || expert()) return;
  const d = data.decisions[turn];
  const mode = step == null ? "inputFrame" : frameMode;
  const tick = mode === "inputFrame" ? d.step : mode === "resultFrame" ? seriesEnd : step;
  for (const id of ["inputFrame","followFrame","resultFrame"]) {
    $(id).disabled = step == null && id !== "inputFrame";
    $(id).setAttribute("aria-pressed", String(mode === id));
  }
  const atInput = tick === d.step;
  $("frameTime").dataset.post = String(!atInput);
  label("frameTime", atInput ? "帧号 " + tick + " · 上层决策输入" + (step == null ? " · 无新增动作帧" : "") :
    "帧号 " + tick + " · " + (mode === "resultFrame" ? "执行后" : "该步动作前") + "，仅供回放。上层输入帧号为 " + d.step + "。");
  if ($("cameras").dataset.tick === String(tick)) return;
  $("cameras").dataset.tick = String(tick);
  $("cameras").replaceChildren(...d.cameras.map((camera,i) => {
    const view = node("figure");
    const image = node("img");
    image.alt = camera.name + " · " + tick;
    image.onerror = () => {
      if (image.isConnected) label("frameTime", "无法读取画面（帧号 " + tick + "），请核对训练包。");
    };
    image.src = route() + record.id + "/frame/" + tick + "/" + i;
    const name = Object.hasOwn(cameraNames,camera.name) ? cameraNames[camera.name] : camera.name;
    const caption = node("figcaption", name + (atInput && camera.depth ? " · 有深度" : ""));
    caption.title = camera.name;
    view.append(image,caption);
    return view;
  }));
}
function render(at) {
  pause();
  const priv = expert();
  const segments = priv ? data.segments : data.segments.filter(s => s.decision_id === data.decisions[turn]?.id);
  let target = data.target;
  let oldFrameClaim = false;
  show("earlier", false);
  show("nested", false);
  $("children").replaceChildren();
  cancelAnimationFrame(frameUpdate);
  delete $("cameras").dataset.tick;
  $("cameras").replaceChildren();
  frameMode = "followFrame";
  $("after").open = false;
  let first = 0;
  if (!priv) {
    if (!Number.isInteger(turn) || turn < 0 || turn >= data.decisions.length) {
      turn = 0;
      return render();
    }
    const d = data.decisions[turn];
    first = d.step;
    target = d.target;
    decisionButtons();
    const all = data.calls.filter(c => c.decision_id === d.id);
    const top = all.filter(c => c.parent_call_id === null);
    const nested = all.filter(c => c.parent_call_id !== null);
    label("inside","执行时的内部调用 · " + nested.length + " 次（不计作上层选择）");
    $("children").replaceChildren(...nested.map(child));
    show("nested", nested.length);
    label("receipt",json(top.map(c => ({call_id:c.call_id, ...c.outcome}))));
    label("history",json(d.recent));
    show("earlier", d.recent.length);
    label("proprio", json(d.proprioception));
    const reused = top.some(c => c.tool === "reobserve" && c.outcome.result.observation_ref === c.start_step);
    oldFrameClaim = reused && target.rationale.includes("Acquire fresh evidence");
    const boundary = top.some(c => c.outcome.result.reason === "episode_boundary");
    const last = d.recent.at(-1);
    const scan = last?.receipt.viewpoint && top.some(c => c.tool === "move_to_pose");
    const fresh = last?.action.tool === "move_to_pose" && d.recent.at(-2)?.receipt.viewpoint &&
      top.some(c => c.tool === "locate") && data.decisions[turn-1]?.step < d.step;
    const note = scan ? "侧视定位有歧义。此次移动只为改变取景，不计作一次物体操作。" :
      fresh ? "腕部已移动。用当前帧重新定位，尚未开始搬运。" :
      reused ? "这次重新观测引用同一时刻的画面，没有新增帧。" :
      last?.receipt.stage === "transport" && top.some(c => c.arguments.query?.includes(" bowl between ")) ?
        "搬运后无法确认落位。这里从当前画面重新定位，尚未发起重抓。" :
      last?.receipt.method === "bowl_on_path" && top.some(c => c.tool === "carry") ?
        "上一条定位已核对另外两只碗。使用本帧测得的位置，向原目标重试一次。" :
      last?.receipt.recoverable && top.some(c => c.arguments.rim_radius_m) ?
        "技能已确认碗仍在起点。重试时调整夹爪与碗沿的接触位置。" :
      boundary ? "本次执行到达环境终点。验收器的成功判定与工具回执分开记录。" :
      "计划与依据由公开指令、调用和先前反馈标注。控制段来自实际执行记录。";
    $("note").title = "原始记录从 0 编号，decision_id = " + d.id;
    label("note", "决策 " + (turn + 1) + " · " + top.map(c => c.call_id).join(", ") + " · " + note);
  } else {
    $("note").removeAttribute("title");
    label("note", "专家目标 " + data.goal + " · 显示初始计划和独立执行的动作。执行中的几何调整未逐次保存为工具调用。");
    for (const id of ["history","receipt","proprio","turns"]) $(id).replaceChildren();
  }
  label("source", target.source);
  label("why", priv ? "专家计划依据 · 程序生成的训练标注" :
    oldFrameClaim ? "历史标注有误 · 此处复用原帧，未获取新画面" : "本次决策依据 · 程序生成的训练标注");
  $("plan").replaceChildren(...target.plan.map(v => node("li",v)));
  label("rationale", target.rationale);
  label("call", json(target.calls));
  $("call").scrollTop = 0;
  show("evidenceTitle", Boolean(target.evidence));
  $("evidence").parentElement.hidden = !target.evidence;
  label("evidence", target.evidence ? json(target.evidence) : "");
  show("series", segments.length);
  show("playback", !priv && segments.length);
  if (!segments.length) {
    step = null;
    label("step","0 步");
    label("window","该次决策没有产生机器人动作。可以展开执行后回执，检查得到的观测或失败原因。");
    finish(first);
    return;
  }
  seriesStart = segments[0].start_step;
  seriesEnd = segments.at(-1).end_step;
  $("scrub").min = seriesStart;
  $("scrub").max = seriesEnd - 1;
  label("window", (priv ? "完整专家执行" : "当前决策") + " · [" + seriesStart + ", " + seriesEnd + ") · " + segments.length + (priv ? " 个执行阶段" : " 个控制段"));
  $("cameraScrub").min = seriesStart;
  $("cameraScrub").max = seriesEnd - 1;
  draw(Number.isInteger(at) && at >= seriesStart && at < seriesEnd ? at : seriesStart);
}
function finish(tick) {
  if (!expert()) {
    $("dashboard").href = "http://127.0.0.1:" + index.dashboard + "/#view=data-engine&episode=" + record.id + "&step=" + tick;
    if (!$("cameras").childElementCount) cameraFrame();
    else if (frameMode === "followFrame") {
      cancelAnimationFrame(frameUpdate);
      frameUpdate = requestAnimationFrame(cameraFrame);
    }
  }
  if (!playing) saveLink();
}
function draw(tick) {
  const vector = data.actions[tick];
  const seg = data.segments.find(s => s.start_step <= tick && s.end_step > tick);
  if (!seg || !vector) throw new Error("缺少对应的动作或阶段");
  step = tick;
  $("scrub").value = step;
  $("cameraScrub").value = step;
  label("playStep", String(step));
  label("step", "step " + step);
  $("vector").replaceChildren(...vector.map((v,i) => node("span", (axes[data.contract]?.[i] ?? i) + "  " + (v < 0 ? "" : "+") + v.toFixed(4))));
  let caption = seg.phase + " · [" + seg.start_step + ", " + seg.end_step + ")";
  if (!expert()) {
    const w = data.windows.find(w => w.start <= step && w.start + w.size > step);
    caption = seg.call_id + " → " + seg.channels.map(c => c.controller).join(" + ") + " · " + caption +
      " · 训练窗口 [" + w.start + ", " + (w.start + w.size) + ")";
  }
  label("phase", caption);
  graph();
  finish(step);
}
function graph() {
  if (!data || step == null || $("series").hidden || $("detail").hidden) return;
  const canvas = $("plot");
  const width = canvas.clientWidth;
  const height = 130;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr,dpr);
  const x = i => seriesEnd - seriesStart === 1 ? width / 2 : 5 + (i - seriesStart) * (width - 10) / (seriesEnd - seriesStart - 1);
  const series = data.actions.slice(seriesStart,seriesEnd);
  const scale = Math.max(1,...series.map(v => Math.max(...v.map(Math.abs))));
  const y = v => height / 2 - v * (height / 2 - 9) / scale;
  ctx.fillStyle = "#dce6ea";
  for(const v of [-scale,0,scale]) ctx.fillRect(0,y(v),width,1);
  const colors = ["#047671","#3354a6","#ca6e27","#7e46ab","#a13958","#488c41","#24517c","#756d53","#9a447a","#465037","#895022","#33677b"];
  series[0].forEach((v,i) => {
    ctx.beginPath();
    ctx.strokeStyle = colors[i % colors.length];
    ctx.lineWidth = 1.25;
    series.forEach((a,k) => ctx.lineTo(x(seriesStart + k),y(a[i])));
    ctx.stroke();
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.arc(x(step),y(data.actions[step][i]),2.4,0,Math.PI * 2);
    ctx.fill();
  });
  ctx.fillStyle = "#0d2737";
  ctx.fillRect(x(step),0,1,height);
}
$("update").onclick = () => load(record?.id, turn, step);
$("collection").onchange = () => {
  collection = $("collection").value;
  mode = collection === "long" ? "long" : "all";
  load();
};
function refilter(keepSidebar, jumpToFeedback = false) {
  if (!index) return;
  const list = filter();
  if (!list.length) {
    pause();
    activeRequest?.abort();
    record = data = null;
    history.replaceState(null, "", "?" + new URLSearchParams({set:collection, filter:mode}));
    status("当前筛选下没有样本。请在目录选择其他筛选条件。");
  } else if (!list.includes(record) || jumpToFeedback) {
    const chosen = list.includes(record) ? record : list[0];
    select(chosen, false, initialDecision(chosen), undefined, keepSidebar);
  } else if (data) saveLink();
}
for (const key of Object.keys(filters)) $(key).onclick = () => {
  mode = key;
  refilter(false, key === "feedback");
};
$("browse").onclick = () => {
  if ($("sidebar").classList.toggle("open")) revealSelection();
};
$("close").onclick = () => $("sidebar").classList.remove("open");
$("student").onclick = () => { if (expert()) select(record,false,turn); };
$("expert").onclick = () => { if (!expert()) select(record,true,turn); };
$("prev").onclick = () => { if (turn > 0) { turn--; render(); } };
$("next").onclick = () => { if (turn + 1 < data.decisions.length) { turn++; render(); } };
function pause() {
  if (playing && data) saveLink();
  cancelAnimationFrame(playing);
  playing = 0;
  label("play", "播放本段");
  $("play").setAttribute("aria-pressed", "false");
}
$("play").onclick = () => {
  if (playing) return pause();
  const start = performance.now();
  const initial = frameMode === "followFrame" && step < seriesEnd - 1 ? step : seriesStart;
  frameMode = "followFrame";
  label("play", "暂停");
  $("play").setAttribute("aria-pressed", "true");
  draw(initial);
  function advance(now) {
    const tick = initial + Math.floor((now - start) * data.hz / 1000);
    if (tick >= seriesEnd) {
      pause();
      draw(seriesEnd - 1);
      frameMode = "resultFrame";
      cameraFrame();
      return;
    }
    if (tick > step) draw(tick);
    playing = requestAnimationFrame(advance);
  }
  playing = requestAnimationFrame(advance);
};
for (const slider of ["scrub","cameraScrub"]) {
  $(slider).oninput = () => {
    pause();
    if (slider === "cameraScrub") frameMode = "followFrame";
    draw(Number($(slider).value));
  };
}
for (const id of ["inputFrame","followFrame","resultFrame"]) {
  $(id).onclick = () => { pause(); frameMode = id; cameraFrame(); };
}
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
for (const k of ["query","env","sensor"]) $(k).oninput = () => refilter(true);
window.addEventListener("resize",graph);
window.addEventListener("keydown",e => {
  if(e.key === "Escape") $("sidebar").classList.remove("open");
});
load(q.get("id"),q.has("turn") ? Number(q.get("turn")) : undefined,q.has("step") ? Number(q.get("step")) : undefined);
