"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
let budgetPreview = null;
let budgetRequest = 0;
let boundaryPreview = null;
const CONTEXT_SECONDS = 10;
const PLAYBACK_RATES = [1, 2, 4];
const groups = { priority: "높은 우선순위", review: "검토 보류", exclude: "제외 후보" };
const feedbackKinds = {
  manual_only: "자동 누락", model_only: "자동만 포함", uncertain: "판정 애매",
  boundary_difference: "경계 차이", policy_loss: "패배 정책 제외",
  independent_omitted: "독립 교전 후보 · 캡컷 미사용",
};

function reviewKind(item) {
  if (item.reasons.includes("loss_review")) return "패배 경기 검토";
  const label = feedbackKinds[item.review_kind] || groups[item.group];
  return item.review_kind === "uncertain"
    ? label + " · " + feedbackKinds[item.difference_direction] : label;
}

const reasons = {
  loss_review: "패배 경기 검토", loss_combat_signal: "교전 추정", multikill: "연속 처치 알림",
  death_wait: "사망·부활 대기", silence: "무음", loss: "패배 경기",
  cancelled: "취소 경기", outside_match: "대기·경기 외 구간",
  style_selected: "스타일 모델 추천", style_omitted: "스타일 모델 제외",
  scene_rank: "장면 추천 순위", independent_scene: "독립 장면 후보",
  objective_flow: "거점 진입·교전 흐름", objective_progress: "거점 진행 변화",
  fight_candidate: "전투 후보", match_result: "경기 결과",
  round_transition: "라운드 전환", team_wipe: "전원 처치", overtime: "연장전",
  off_game_reaction: "경기 밖 리액션",
  visual_surprise_candidate: "놀란 표정 후보", visual_wide_mouth: "입 벌림",
  visual_mouth_cover: "입 가리기", laughter: "웃음", vocal_burst: "강한 발성",
  whisper_expression: "음성 리액션", whisper_and_vocal_burst: "발성·전사",
  chat_laughter: "채팅 웃음", chat_exclamation: "채팅 감탄",
};
const choices = { keep: "남기기", cut: "자르기", boundary: "앞뒤 경계만 조정" };
const state = {
  project: null, item: null, filter: "all", mode: "source",
  sequence: false, spanIndex: 0, armed: false, pendingSeek: null,
  saving: false, exporting: false, loadId: 0, context: null,
};

function timecode(seconds) {
  const tenths = Math.round(seconds * 10);
  const hours = Math.floor(tenths / 36000);
  const minutes = Math.floor(tenths / 600) % 60;
  const secs = Math.floor(tenths / 10) % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return [hours, minutes, secs].map(pad).join(":") + "." + tenths % 10;
}

function node(tag, name, content) {
  const element = document.createElement(tag);
  element.className = name;
  element.textContent = content;
  return element;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "요청에 실패했습니다.");
  return data;
}

function queue() {
  const project = state.project;
  if (!project) return [];
  return project.items.filter((item) =>
    (state.filter === "all" || (item.review_kind || item.group) === state.filter ||
      (state.filter === "loss_review" && item.reasons.includes("loss_review"))) &&
    (!$("pending-only").checked || !project.decisions[item.id]));
}

function capcutPercent(item) {
  if (item.capcut_kept === null) return null;
  const ratio = item.capcut_kept_seconds / (item.end - item.start) * 100;
  if (ratio > 0 && ratio < 0.5) return "<1%";
  if (ratio >= 99.5 && ratio < 99.999) return ">99%";
  return Math.min(100, Math.round(ratio)) + "%";
}

function showTimelinePosition(time) {
  if (!state.project) return;
  const slider = $("timeline-scrubber");
  const fraction = Math.min(1, Math.max(0, time / state.project.duration));
  $("timeline-playhead").style.left = fraction * 100 + "%";
  $("timeline-position").textContent = timecode(time);
  slider.setAttribute("aria-valuetext", timecode(time));
}

function renderTimeline() {
  const { project } = state;
  $("source-timeline").hidden = !project || project.review_only;
  if (!project || project.review_only) return;
  const { timeline, duration } = project;
  $("timeline-durations").textContent = "원본 " + timecode(duration) +
    " · 편집 " + timecode(timeline.duration_seconds);
  $("timeline-reduction").textContent = timeline.reduction_percent.toFixed(1) + "% 단축";
  $("timeline-scrubber").max = duration;
  $("timeline-spans").replaceChildren(...timeline.kept.map(([start, end]) => {
    const piece = document.createElement("span");
    piece.style.left = start / duration * 100 + "%";
    piece.style.width = (end - start) / duration * 100 + "%";
    return piece;
  }));
  $("timeline-ticks").replaceChildren(...[0, 0.25, 0.5, 0.75, 1].map((fraction) =>
    node("span", "", timecode(duration * fraction).split(".")[0])));
}

function browseTimeline(time) {
  closeBoundary();
  if (!state.project) return;
  video.pause();
  state.item = null;
  state.context = null;
  state.armed = false;
  state.sequence = false;
  state.mode = "source";
  $("save-status").textContent = "";
  seek(time, false);
  showTimelinePosition(time);
  renderSelection();
  renderQueue();
}

function renderQueue() {
  const project = state.project;
  const items = queue();
  const list = $("queue-list");
  const scroll = list.scrollTop;
  const rows = items.map((item) => {
    const button = node("button", "queue-item", "");
    button.dataset.item = item.id;
    button.setAttribute("aria-current", String(state.item === item));
    const main = node("span", "queue-main", "");
    main.append(node("span", "chip " + item.group, reviewKind(item)),
      node("span", "timecode", timecode(item.start)));
    button.append(main);
    const choice = project.decisions[item.id]?.decision;
    if (choice) button.append(node("span", "queue-choice " + choice, choices[choice]));
    const ratio = capcutPercent(item);
    const tags = item.reasons.map((reason) => reasons[reason] || reason);
    if (item.review_order) tags.push("검토 순서 " + item.review_order, "모델 " + item.model_kept_seconds.toFixed(1) + "초");
    else if (item.score != null) tags.unshift("추천 " + Math.round(item.score * 100));
    if (ratio !== null) tags.push("캡컷 사용 " + ratio);
    button.append(node("span", "queue-note", tags.join(" · ")));
    if (item.evidence?.length) button.append(node("span", "queue-evidence",
      item.evidence.slice(0,2).map((entry) => entry.text).join(" · ")));

    button.addEventListener("click", () => selectItem(item, true));
    const row = document.createElement("li");
    row.append(button);
    return row;
  });
  list.replaceChildren(...rows);
  if (!rows.length) list.append(node("li", "empty-list", "조건에 맞는 구간이 없습니다."));
  list.scrollTop = scroll;
  const total = project?.items.length || 0;
  const judged = project?.items.filter((item) => project.decisions[item.id]).length || 0;
  const high = project?.items.filter((item) => item.group === "priority").length || 0;
  $("export").hidden = Boolean(project?.review_only);
  $("start-captions").disabled = !project || project.review_only || state.saving ||
    captionBusy || captionBatchBusy || captionExportBusy;
  $("export").disabled = !project?.export_available || state.saving || state.exporting;
  $("standard-filters").hidden = Boolean(project?.review_only);
  $("feedback-filters").hidden = !project?.review_only;
  for (const button of $("feedback-filters").querySelectorAll("[data-filter]")) {
    button.hidden = button.dataset.filter !== "all" &&
      !project?.items.some((item) => item.review_kind === button.dataset.filter);
  }
  $("progress-text").textContent = judged + " / " + total + " 판정";
  $("progress").max = total || 1;
  $("progress").value = judged;
  $("queue-stats").textContent = "표시 " + items.length + "개" +
    (project?.review_only ? " · 판정에 도움이 될 순서" : " · 높은 우선순위 " + high + "개");
  $("play-priority").disabled = !state.sequence && !(project && nextPriority());
  $("play-priority").textContent = state.sequence ? "■ 순차 재생 중지" : "▶ 우선순위 재생";
  document.querySelector('[data-filter="loss_review"]').hidden = !state.project?.items.some(
    (item) => item.reasons.includes("loss_review"));
  for (const filter of document.querySelectorAll("[data-filter]")) {
    filter.setAttribute("aria-pressed", String(filter.dataset.filter === state.filter));
  }
  const index = items.indexOf(state.item);
  $("previous").disabled = index <= 0;
  $("next").disabled = !items.length || index === items.length - 1;
}

function renderSelection() {
  const item = state.item;
  const choice = item && state.project.decisions[item.id]?.decision;
  $("selected-group").className = "chip " + (item?.group || "");
  $("selected-group").textContent = item ? reviewKind(item) : "";
  $("selected-title").textContent = item
    ? timecode(item.start) + " – " + timecode(item.end) : "검토할 구간을 선택하세요";
  $("selected-duration").textContent = item ? (item.end - item.start).toFixed(1) + "초" : "";
  $("mode-source").setAttribute("aria-pressed", String(state.mode === "source"));
  $("mode-model").setAttribute("aria-pressed", String(state.mode === "model"));
  $("mode-model").hidden = !state.project?.review_only;
  $("mode-model").disabled = !item?.model_kept?.length;
  $("mode-capcut").setAttribute("aria-pressed", String(state.mode === "capcut"));
  $("mode-exact").setAttribute("aria-pressed", String(state.mode === "exact"));
  $("mode-exact").disabled = !item;
  $("mode-source").disabled = !item;
  renderContext();
  const evidence = item?.evidence ?? [];
  $("clip-evidence").hidden = !item || item.group === "exclude";
  $("clip-evidence-list").replaceChildren(...(evidence.length
    ? evidence.map((row) => node("li", "", timecode(row.time) + " · " + row.text))
    : [node("li", "muted", "이 클립에 저장된 화면·음성 근거가 없습니다.")]));
  $("mode-capcut").disabled = !item?.capcut_kept?.length;
  $("reasons").replaceChildren(...(item?.reasons || []).map((reason) => node("span", "reason", reasons[reason] || reason)));
  const ratio = item ? capcutPercent(item) : null;
  $("capcut-ratio").textContent = ratio === null ? "—" : ratio;
  $("capcut-detail").textContent = !item ? "구간을 선택하면 사용 범위가 표시됩니다."
    : ratio === null ? "이 프로젝트의 캡컷 사용 범위를 불러올 수 없습니다."
    : (item.end - item.start).toFixed(2) + "초 중 " + item.capcut_kept_seconds.toFixed(2) + "초 사용";
  $("model-detail").hidden = !item?.review_kind;
  if (item?.review_kind) {
    const ranges = item.model_kept.map(([start, end]) => timecode(start) + " – " + timecode(end));
    $("model-detail").textContent = "모델 추천 " + item.model_kept_seconds.toFixed(2) + "초" +
      (ranges.length ? " · " + ranges.join(", ") : "");
  }
  const bar = $("cut-bar");
  bar.hidden = ratio === null;
  bar.setAttribute("aria-label", ratio === null ? "" : "이 구간에서 캡컷이 사용한 비율 " + ratio);
  bar.replaceChildren(...(item?.capcut_kept || []).map(([start, end]) => {
    const range = document.createElement("span");
    range.style.left = ((start - item.start) / (item.end - item.start) * 100) + "%";
    range.style.width = ((end - start) / (item.end - item.start) * 100) + "%";
    range.title = timecode(start) + " – " + timecode(end);
    return range;
  }));
  const adjustment = item && state.project.decisions[item.id]?.adjusted_seconds;
  $("decision-help").textContent = adjustment
    ? "조정한 범위 " + adjustment.map(exactTimecode).join(" – ")
    : choice ? "이 구간을 ‘" + choices[choice] + "’로 판정했습니다." : "선택한 구간의 판정을 저장합니다.";
  $("boundary").disabled = !item || state.saving;
  $("boundary-save").disabled = !item || state.saving;
  for (const action of ["keep", "cut"]) {
    $(action).setAttribute("aria-pressed", String(choice === action));
    $(action).disabled = !item || state.saving;
  }
  $("clear").disabled = !choice || state.saving;
  $("budget-preview-button").hidden = !state.project?.budget_available || !item?.reasons.includes("objective_flow");
  $("budget-preview-button").disabled = state.saving;
}

function renderContext() {
  const item = state.item;
  const visible = item && state.mode === "source";
  const [start, end] = state.context || [0, 0];
  $("extend-before").disabled = !visible || start <= 0;
  $("extend-after").disabled = !visible || end >= state.project.duration;
  $("context-range").textContent = visible ? timecode(start) + " – " + timecode(end) : "";
  const bar = $("context-bar");
  bar.hidden = !visible;
  bar.replaceChildren();
  if (visible) {
    const marker = document.createElement("span");
    marker.style.left = ((item.start - start) / (end - start) * 100) + "%";
    marker.style.width = ((item.end - item.start) / (end - start) * 100) + "%";
    marker.title = "판정 구간 " + timecode(item.start) + " – " + timecode(item.end);
    bar.append(marker);
  }
}

function extendContext(side) {
  if (state.mode !== "source" || !state.context) return;
  const [start, end] = state.context;
  if (side === "before") {
    state.context[0] = Math.max(0, start - CONTEXT_SECONDS);
    state.armed = true;
    seek(state.context[0], true);
  } else {
    state.context[1] = Math.min(state.project.duration, end + CONTEXT_SECONDS);
    state.armed = true;
    if (video.currentTime >= end - 0.15) seek(Math.max(start, end - 0.15), true);
    else if (video.paused) playMedia();
  }
  renderContext();
}

function reportPlayer(message) {
  $("player-message").textContent = message;
  $("player-message").hidden = !message;
}

function showPlaybackRate() {
  $("playback-speed").textContent = video.playbackRate + "×";
}

function cyclePlaybackRate() {
  if (!state.project) return;
  const index = PLAYBACK_RATES.indexOf(video.playbackRate);
  video.playbackRate = PLAYBACK_RATES[(index + 1) % PLAYBACK_RATES.length];
}

function togglePlayback() {
  if (!state.project) return;
  if (video.paused) {
    video.playbackRate = 1;
    playMedia();
  } else {
    video.pause();
  }
}

video.addEventListener("ratechange", showPlaybackRate);
video.addEventListener("play", () => {
  // Covers both the player controls and keyboard resume.
  video.playbackRate = 1;
});

function playMedia() {
  video.play().catch((error) => {
    if (error.name === "NotSupportedError") reportPlayer("이 브라우저에서 원본 영상을 재생할 수 없습니다.");
  });
}

function seek(start, autoplay) {
  state.pendingSeek = { start, autoplay };
  if (!video.readyState) return;
  state.pendingSeek = null;
  video.currentTime = start;
  if (autoplay) playMedia();
}

function currentSpans() {
  const item = state.item;
  if (!item) return [];
  if (state.mode === "capcut") return item.capcut_kept;
  if (state.mode === "model") return item.model_kept;
  if (state.mode === "boundary") return [boundaryPreview];
  if (state.mode === "exact") return [[item.start, item.end]];
  return [state.context];
}

function selectItem(item, autoplay = false, inSequence = false) {
  clearBudgetPreview();
  closeBoundary();
  video.pause();
  state.sequence = inSequence;
  state.item = item;
  state.context = [Math.max(0, item.start - CONTEXT_SECONDS),
    Math.min(state.project.duration, item.end + CONTEXT_SECONDS)];
  state.mode = "source";
  state.spanIndex = 0;
  state.armed = true;
  $("save-status").textContent = "";
  seek(state.context[0], autoplay);
  renderQueue();
  renderSelection();
  $("queue-list").querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
}

function changeMode(mode) {
  if (!state.item || mode === state.mode) return;
  if (mode === "capcut" && !state.item.capcut_kept?.length) return;
  if (mode === "model" && !state.item.model_kept?.length) return;
  const paused = video.paused;
  state.mode = mode;
  state.spanIndex = 0;
  state.armed = true;
  seek(currentSpans()[0][0], !paused);
  renderSelection();
}

function nextPriority(after = null) {
  const items = state.project.items;
  const later = items.slice(after ? items.indexOf(after) + 1 : 0);
  return later.find((item) => item.group === "priority" && !state.project.decisions[item.id] &&
    (state.filter !== "loss_review" || item.reasons.includes("loss_review")) &&
    (!state.project.review_only || state.filter === "all" || item.review_kind === state.filter));
}

function finishSpan() {
  const spans = currentSpans();
  if (spans[state.spanIndex + 1]) {
    state.spanIndex += 1;
    seek(spans[state.spanIndex][0], true);
    return;
  }
  const item = state.item;
  const next = state.sequence && nextPriority(item);
  if (next) {
    selectItem(next, true, true);
    return;
  }
  state.sequence = false;
  state.armed = false;
  video.pause();
  const end = spans[state.spanIndex][1];
  if (video.currentTime > end) video.currentTime = end;
  renderQueue();
}

video.addEventListener("loadedmetadata", () => {
  const pending = state.pendingSeek;
  if (pending) seek(pending.start, pending.autoplay);
});
video.addEventListener("timeupdate", () => {
  $("timeline-scrubber").value = video.currentTime;
  showTimelinePosition(video.currentTime);
  const span = currentSpans()[state.spanIndex];
  if (span && state.armed && !video.paused && !video.seeking && video.currentTime >= span[1]) finishSpan();
});
video.addEventListener("ended", () => {
  if (state.armed && currentSpans()[state.spanIndex]) finishSpan();
});
video.addEventListener("play", () => {
  const span = currentSpans()[state.spanIndex];
  if (!span) return;
  if (!state.armed || video.currentTime < span[0] - 0.15 || video.currentTime >= span[1]) {
    state.spanIndex = 0;
    state.armed = true;
    seek(currentSpans()[0][0], false);
  }
});
video.addEventListener("error", () => {
  if (video.getAttribute("src")) reportPlayer("원본 영상을 불러오지 못했습니다. 파일 위치와 브라우저의 MP4 재생 지원을 확인하세요.");
});

function changeFilter(filter) {
  state.filter = filter;
  renderQueue();
}

function navigate(offset) {
  const items = queue();
  const item = items[items.indexOf(state.item) + offset];
  if (item) selectItem(item, true);
}

async function save(choice, adjustment = null) {
  if (!state.item || state.saving) return;
  const { project, item } = state;
  clearBudgetPreview();
  state.saving = true;
  renderQueue();
  $("save-status").textContent = "저장 중";
  renderSelection();
  try {
    const result = await request("/api/projects/" + project.id + "/decision", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: item.id, choice, adjustment }),
    });
    project.decisions = result.decisions;
    project.timeline = result.timeline;
    refreshMetrics(project);
    if (state.project === project) renderTimeline();
    if (state.project === project && state.item === item) {
      if (choice === "boundary") closeBoundary();
      $("save-status").textContent = "저장됨";
    }
  } catch (error) {
    if (state.project === project) $("save-status").textContent = "저장 실패 · " + error.message;
  } finally {
    if (state.project === project) {
      state.saving = false;
      renderQueue();
      renderSelection();
    }
  }
}

function exactTimecode(seconds) {
  const ms = Math.round(seconds * 1000);
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor(ms / 60000) % 60;
  const secs = Math.floor(ms / 1000) % 60;
  return [hours, minutes, secs].map((value) => String(value).padStart(2, "0")).join(":")
    + "." + String(ms % 1000).padStart(3, "0");
}

function parseBoundary(value) {
  const text = value.trim();
  if (/^\d+(?:\.\d+)?$/.test(text)) return Number(text);
  const match = /^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$/.exec(text);
  return match ? 3600 * Number(match[1]) + 60 * Number(match[2]) + Number(match[3]) : NaN;
}

function closeBoundary() {
  $("boundary-editor").hidden = true;
  $("boundary").setAttribute("aria-expanded", "false");
  $("boundary-status").textContent = "";
}

function openBoundary() {
  if (!state.item) return;
  const adjustment = state.project.decisions[state.item.id]?.adjusted_seconds;
  const [start, end] = adjustment || [state.item.start, state.item.end];
  $("boundary-start").value = exactTimecode(start);
  $("boundary-end").value = exactTimecode(end);
  $("boundary-status").textContent = "";
  $("boundary-editor").hidden = false;
  $("boundary").setAttribute("aria-expanded", "true");
  $("boundary-start").focus();
}

function boundaryInput() {
  const start = parseBoundary($("boundary-start").value);
  const end = parseBoundary($("boundary-end").value);
  if (!(start >= 0 && start < end && end <= state.project.duration
        && Math.max(start, state.item.start) < Math.min(end, state.item.end))) {
    $("boundary-status").textContent = "시작·끝을 확인하세요. 기존 장면과 겹치는 원본 범위를 입력할 수 있습니다.";
    return null;
  }
  $("boundary-status").textContent = "";
  return [start, end];
}

function previewBoundary() {
  const interval = boundaryInput();
  if (!interval) return;
  boundaryPreview = interval;
  state.sequence = false;
  state.spanIndex = 0;
  state.armed = true;
  state.mode = "boundary";
  seek(interval[0], true);
  renderSelection();
}

function clearBudgetPreview() {
  budgetPreview = null;
  budgetRequest += 1;
  $("budget-panel").hidden = true;
  $("budget-changes").hidden = true;
  $("budget-export").hidden = true;
  $("budget-export").disabled = false;
}

function budgetRanges(id, ranges) {
  const items = ranges.map(([start, end]) => {
    const row = document.createElement("li");
    const button = node("button", "budget-range", timecode(start) + " – " + timecode(end));
    button.addEventListener("click", () => browseTimeline(start));
    row.append(button);
    return row;
  });
  $(id).replaceChildren(...items);
}

async function previewBudget() {
  const { project, item } = state;
  if (!project?.budget_available || !item?.reasons.includes("objective_flow")) return;
  clearBudgetPreview();
  const requestId = budgetRequest;
  $("budget-panel").hidden = false;
  $("budget-status").textContent = "교체 구간 계산 중…";
  const url = "/api/projects/" + project.id + "/budget";
  try {
    const plan = await request(url + "?item=" + encodeURIComponent(item.id));
    if (requestId !== budgetRequest) return;
    if (!plan.changes.length) {
      $("budget-status").textContent = "이미 이 장면 전체가 편집에 들어 있습니다.";
      return;
    }
    const change = plan.changes[0];
    const seconds = (ranges) => {
      const microseconds = ranges.reduce((total, [start, end]) =>
        total + Math.round(end * 1000000) - Math.round(start * 1000000), 0);
      return (Math.round(microseconds / 100000) / 10).toFixed(1);
    };
    $("budget-status").textContent = "편집 길이 " + timecode(plan.duration_seconds) + " 유지";
    $("budget-added-title").textContent = "추가 " + seconds(change.added) + "초";
    $("budget-removed-title").textContent = "제외 " + seconds(change.removed) + "초";
    budgetRanges("budget-added", change.added);
    budgetRanges("budget-removed", change.removed);
    budgetPreview = { url, itemId: item.id, token: plan.token };
    $("budget-changes").hidden = false;
    $("budget-export").hidden = !project.capcut_available;
    $("budget-panel").scrollIntoView({ block: "nearest" });
  } catch (error) {
    if (requestId === budgetRequest) $("budget-status").textContent = error.message;
  }
}

async function exportBudget() {
  const preview = budgetPreview;
  if (!preview) return;
  $("budget-export").disabled = true;
  $("budget-status").textContent = "교체안의 새 캡컷 초안 만드는 중…";
  try {
    const result = await request(preview.url, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ item_id: preview.itemId, token: preview.token }),
    });
    if (budgetPreview === preview) {
      $("budget-status").textContent = result.name + " · " + timecode(result.duration_seconds);
      $("budget-export").hidden = true;
    }
  } catch (error) {
    if (budgetPreview === preview) {
      $("budget-status").textContent = "초안 생성 실패 · " + error.message;
      $("budget-export").disabled = false;
    }
  }
}

function exportStatus(message) {
  $("export-status").textContent = message;
  $("export-status").hidden = !message;
}

async function exportProject() {
  const project = state.project;
  if (!project?.export_available || project.review_only || state.saving || state.exporting) return;
  state.exporting = true;
  renderQueue();
  exportStatus("새 캡컷 프로젝트 만드는 중…");
  try {
    const result = await request("/api/projects/" + project.id + "/export", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    exportStatus(result.name + " · " + result.clips + "개 클립 · " +
      timecode(result.duration_seconds) + " · " + result.removed_seconds.toFixed(1) +
      "초 제거 · 캡컷 홈의 로컬 프로젝트에서 여세요.");
  } catch (error) {
    exportStatus("내보내기 실패 · " + error.message);
  } finally {
    state.exporting = false;
    renderQueue();
  }
}

function reportFatal(message) {
  $("fatal").textContent = message;
  $("fatal").hidden = !message;
}

async function openProject(id) {
  clearBudgetPreview();
  closeBoundary();
  const loadId = ++state.loadId;
  video.pause();
  state.sequence = false;
  reportFatal("");
  try {
    const project = await request("/api/projects/" + id);
    if (loadId !== state.loadId) return;
    stopReviewClock();
    state.project = project;
    metrics = null;
    renderMetrics();
    refreshMetrics(project);
    $("caption-show-all").checked = false;
    $("caption-show-all-label").hidden = true;
    $("caption-review").hidden = true;
    $("caption-batch-actions").hidden = true;
    $("caption-batch-status").textContent = "";
    captionRows = [];
    $("caption-download").hidden = true;
    $("caption-export").hidden = true;
    $("caption-export-status").textContent = "";
    $("caption-status").textContent = "";
    $("training-label-link").hidden = false;
    $("training-label-link").href = "/api/projects/" + project.id + "/labels";
    $("training-label-link").download = project.id + "-scene-labels.json";
    state.item = null;
    state.saving = false;
    state.mode = "source";
    state.armed = false;
    state.pendingSeek = null;
    $("save-status").textContent = "";
    $("project-title").textContent = project.file_name;
    $("project-subtitle").textContent = "프로젝트 " + project.name + " · 원본 " + timecode(project.duration);
    const partial = project.duration - project.analyzed_seconds > 0.1;
    const coverage = $("analysis-coverage");
    coverage.hidden = !partial && !project.review_only;
    coverage.textContent = project.review_only
      ? (project.items.some((item) => item.review_kind === "independent_omitted")
        ? "학습용 검토 · 수동 편집한 경기 안에서 캡컷이 쓰지 않은 교전 후보를 확인합니다."
        : "학습용 검토 · 수동 편집에 사용한 경기만 비교합니다.")
      : "부분 분석 " + (project.analyzed_seconds / project.duration * 100).toFixed(1) +
      "% · " + timecode(project.duration - project.analyzed_seconds) +
      "은 후보를 분석하지 않았으며 내보낼 때 원본 그대로 이어집니다.";
    $("export").textContent = partial ? "부분 분석을 캡컷으로 내보내기" : "캡컷으로 내보내기";
    $("project-picker").value = project.id;
    const url = new URL(window.location.href);
    url.searchParams.set("project", project.id);
    history.replaceState(null, "", url);
    reportPlayer("");
    video.src = project.video_url;
    renderTimeline();
    $("timeline-scrubber").value = 0;
    showTimelinePosition(0);
    changeFilter("all");
    const first = nextPriority() || project.items[0];
    if (first) selectItem(first);
    else renderSelection();
  } catch (error) {
    if (loadId === state.loadId) {
      $("project-picker").value = state.project?.id || "";
      reportFatal(error.message);
    }
  }
}

async function projectOptions() {
  const projects = await request("/api/projects");
  $("project-picker").replaceChildren(...projects.map((project) => {
    const title = project.id.startsWith("upload-") ? project.file_name :
      project.name + (project.review_only ? " 학습 검토 · " : " · ") + project.file_name;
    const option = node("option", "", title);
    option.value = project.id;
    return option;
  }));
  return projects;
}

async function pollJob(id, show) {
  for (;;) {
    const job = await request("/api/jobs/" + id);
    show(job.message);
    if (job.state === "done") return job.result;
    if (job.state === "failed") throw new Error(job.message);
    await new Promise((resolve) => setTimeout(resolve, 1200));
  }
}

const jsonPost = (body) => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});
let captionBusy = false;

$("start-upload").addEventListener("click", async () => {
  const input = $("upload-video");
  const file = input.files[0];
  const status = $("upload-status");
  if (!file) {
    status.textContent = "MP4를 먼저 선택하세요.";
    input.focus();
    return;
  }
  $("start-upload").disabled = true;
  status.textContent = "Mac에 영상 업로드 중";
  try {
    const ticket = await request("/api/uploads?filename=" + encodeURIComponent(file.name),
                                 { method: "POST", body: file });
    const done = await pollJob(ticket.job, (message) => status.textContent = message);
    await projectOptions();
    await openProject(done.project);
    status.textContent = "1차 컷편집 완료";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    $("start-upload").disabled = false;
  }
});

let captionRows = [];
let captionBatchBusy = false;
let captionExportBusy = false;

function pendingSuggestion(entry) {
  if (entry.saved || entry.saving) return null;
  if (entry.row.suggestions.includes(entry.input.value)) return entry.input.value;
  return entry.input.value === entry.row.text ? entry.row.suggestions[0] ?? null : null;
}

function renderCaptionActions() {
  const canApply = captionRows.filter((entry) => pendingSuggestion(entry));
  const selectedCount = canApply.filter((entry) => entry.check.checked).length;
  const blocked = captionBusy || captionBatchBusy || captionExportBusy || captionRows.some((entry) => entry.saving);
  $("caption-export").disabled = blocked;
  $("caption-apply-selected").disabled = blocked || selectedCount === 0;
  $("caption-apply-all").disabled = blocked || canApply.length === 0;
  $("caption-apply-selected").textContent = "선택한 제안 적용 (" + selectedCount + ")";
  $("caption-apply-all").textContent = "전체 제안 적용 (" + canApply.length + ")";
  const selectAll = $("caption-select-all");
  selectAll.disabled = blocked || canApply.length === 0;
  selectAll.checked = canApply.length > 0 && selectedCount === canApply.length;
  selectAll.indeterminate = selectedCount > 0 && selectedCount < canApply.length;
  for (const entry of captionRows) {
    entry.check.disabled = blocked || !pendingSuggestion(entry);
    if (!pendingSuggestion(entry)) entry.check.checked = false;
    entry.save.disabled = blocked || entry.excluded;
    entry.exclude.disabled = blocked;
    entry.input.disabled = captionBatchBusy || entry.saving || entry.excluded;
    for (const option of entry.options.querySelectorAll("button")) {
      option.disabled = captionBatchBusy || entry.saving || entry.excluded;
      option.setAttribute("aria-pressed", String(option.textContent === entry.input.value));
    }
  }
}

function markCaptionSaved(entry, record) {
  entry.excluded = Boolean(record.excluded);
  entry.saved = entry.excluded || Boolean(record.corrected);
  entry.input.value = record.corrected || entry.row.text;
  entry.exclude.textContent = entry.excluded ? "제외 취소" : "자막 제외";
  entry.status.textContent = entry.excluded ? "제외됨 · SRT 갱신" : "저장됨 · SRT 갱신";
  entry.check.checked = false;
}

function captionRow(row, project) {
  const card = node("article", "caption-row", "");
  const markup = node("p", "muted", timecode(row.start) + " – " + timecode(row.end) +
    (row.reasons.length ? " · " + row.reasons.join(" · ") : " · 기존 검토 목록 밖"));
  const input = node("textarea", "", "");
  input.setAttribute("aria-label", "수정 자막");
  input.value = row.corrected || row.text;
  const check = document.createElement("input");
  check.type = "checkbox";
  const label = node("label", "", "");
  label.append(check, document.createTextNode(" 이 줄 적용"));
  const options = node("div", "caption-options", "");
  const save = node("button", "small-button", "수정 저장");
  const exclude = node("button", "small-button", row.excluded ? "제외 취소" : "자막 제외");
  const status = node("span", "", row.excluded ? "제외됨" : row.corrected ? "저장됨" : "");
  const entry = {row, card, check, input, save, exclude, options, status,
                 excluded: Boolean(row.excluded), saved: Boolean(row.corrected || row.excluded), saving: false};
  captionRows.push(entry);
  label.hidden = row.suggestions.length === 0;
  check.addEventListener("change", renderCaptionActions);
  input.addEventListener("input", renderCaptionActions);
  for (const suggestion of row.suggestions) {
    const option = node("button", "small-button", suggestion);
    option.addEventListener("click", () => {
      input.value = suggestion;
      input.focus();
      renderCaptionActions();
    });
    options.append(option);
  }
  status.setAttribute("role", "status");
  save.addEventListener("click", async () => {
    entry.saving = true;
    renderCaptionActions();
    try {
      const saved = await request("/api/projects/" + project.id + "/caption-decision",
                                  jsonPost({id: row.id, corrected: input.value}));
      markCaptionSaved(entry, saved);
      refreshMetrics(project);
    } catch (error) {
      status.textContent = error.message;
    } finally {
      entry.saving = false;
      renderCaptionActions();
    }
  });
  exclude.addEventListener("click", async () => {
    entry.saving = true;
    renderCaptionActions();
    try {
      const record = await request("/api/projects/" + project.id + "/caption-decision",
                                   jsonPost({id: row.id, excluded: !entry.excluded}));
      markCaptionSaved(entry, record);
      refreshMetrics(project);
    } catch (error) {
      status.textContent = error.message;
    } finally {
      entry.saving = false;
      renderCaptionActions();
    }
  });
  card.append(markup, label);
  if (row.before) card.append(node("p", "muted", "이전 줄 · " + row.before));
  card.append(node("p", "", "원문 · " + row.text));
  if (row.after) card.append(node("p", "muted", "다음 줄 · " + row.after));
  const actions = node("div", "caption-options", "");
  actions.append(save, exclude, status);
  card.append(options, input, actions);
  return card;
}

async function applyCaptionBatch(selectedOnly) {
  if (captionBatchBusy || captionBusy || captionRows.some((entry) => entry.saving)) return;
  const project = state.project;
  const rows = captionRows.filter((entry) => pendingSuggestion(entry) && (!selectedOnly || entry.check.checked));
  if (!project || rows.length === 0) return;
  const status = $("caption-batch-status");
  const items = rows.map((entry) => ({id: entry.row.id, suggestion: pendingSuggestion(entry)}));
  captionBatchBusy = true;
  renderCaptionActions();
  renderQueue();
  status.textContent = "제안 저장 중";
  try {
    const result = await request("/api/projects/" + project.id + "/caption-batch", jsonPost({items}));
    if (state.project !== project) return;
    for (const entry of rows) {
      const saved = result.applied[entry.row.id] || result.skipped[entry.row.id];
      if (saved) markCaptionSaved(entry, saved);
    }
    refreshMetrics(project);
    const skipped = Object.keys(result.skipped).length;
    status.textContent = Object.keys(result.applied).length + "줄 저장 · SRT 갱신" +
      (skipped ? " · 이미 저장된 " + skipped + "줄 유지" : "");
  } catch (error) {
    if (state.project === project) status.textContent = error.message;
  } finally {
    captionBatchBusy = false;
    renderCaptionActions();
    renderQueue();
  }
}

$("caption-select-all").addEventListener("change", (event) => {
  for (const entry of captionRows) entry.check.checked = Boolean(pendingSuggestion(entry)) && event.target.checked;
  renderCaptionActions();
});
$("caption-apply-selected").addEventListener("click", () => applyCaptionBatch(true));
$("caption-apply-all").addEventListener("click", () => applyCaptionBatch(false));

$("caption-export").addEventListener("click", async () => {
  const project = state.project;
  if (!project || captionExportBusy || $("caption-export").hidden) return;
  captionExportBusy = true;
  renderCaptionActions();
  renderQueue();
  const status = $("caption-export-status");
  status.textContent = "자막을 반영한 새 캡컷 프로젝트 만드는 중";
  try {
    const result = await request("/api/projects/" + project.id + "/caption-export", jsonPost({}));
    if (state.project !== project) return;
    status.textContent = result.name + " · 자막 " + result.changed + "줄 변경 · " +
      result.removed + "줄 제외 · 캡컷 홈의 로컬 프로젝트에서 여세요.";
  } catch (error) {
    if (state.project === project) status.textContent = error.message;
  } finally {
    captionExportBusy = false;
    renderCaptionActions();
    renderQueue();
  }
});

$("start-captions").addEventListener("click", async () => {
  const project = state.project;
  if (!project || project.review_only || captionBusy || captionBatchBusy || state.saving) return;
  captionBusy = true;
  syncReviewClock();
  renderCaptionActions();
  renderQueue();
  const status = $("caption-status");
  status.textContent = "확정 컷과 캡컷 자막 확인 중";
  try {
    const ticket = await request("/api/projects/" + project.id + "/captions", jsonPost({}));
    const result = await pollJob(ticket.job, (message) => {
      if (state.project === project) status.textContent = message;
    });
    if (state.project !== project) return;
    status.textContent = (result.origin === "capcut" ? "캡컷 자막" : "Whisper 자막") +
      " " + result.total + "줄 · 검토 " + result.rows.length + "줄" +
      (result.excluded_game ? " · 게임 대사 " + result.excluded_game + "줄 제외" : "") +
      (result.trimmed_game ? " · 혼합 " + result.trimmed_game + "줄 일부 제외" : "");
    const view = $("caption-review");
    captionRows = [];
    $("caption-show-all-label").hidden = !(result.all_rows?.length);
    $("caption-show-all").checked = false;
    $("caption-batch-actions").hidden = !result.rows.some((row) => row.suggestions.length);
    $("caption-batch-status").textContent = "";
    view.replaceChildren(...(result.all_rows || result.rows).map((row) => captionRow(row, project)));
    renderCaptionVisibility();
    refreshMetrics(project);
    $("caption-download").href = "/api/projects/" + project.id + "/captions.srt";
    $("caption-download").hidden = result.total === 0;
    $("caption-export").hidden = result.origin !== "capcut";
    $("caption-export-status").textContent = "";
  } catch (error) {
    if (state.project === project) status.textContent = error.message;
  } finally {
    captionBusy = false;
    syncReviewClock();
    renderCaptionActions();
    renderQueue();
  }
});

function renderCaptionVisibility() {
  const all = $("caption-show-all").checked;
  for (const entry of captionRows) entry.card.hidden = !all && entry.row.flagged === false && !entry.saved;
  $("caption-review").hidden = !captionRows.some((entry) => !entry.card.hidden);
}

$("caption-show-all").addEventListener("change", renderCaptionVisibility);

let metrics = null;
let reviewClock = null;
let lastClockSave = 0;
let metricVersion = 0;
let elapsedClock = (clock) => clock.elapsed +
  (clock.since === null ? 0 : (performance.now() - clock.since) / 1000);

function renderMetrics() {
  $("review-metrics").hidden = !state.project;
  function set(id, value, unit) {
    $(id).textContent = value == null ? "—" : value.toFixed(unit === "초" ? 1 : 0) + unit;
  }
  set("metric-restore", metrics?.cuts?.restored_seconds, "초");
  set("metric-trim", metrics?.cuts?.trimmed_seconds, "초");
  set("metric-caption-adopted", metrics?.captions?.suggestion, "건");
  set("metric-caption-manual", metrics?.captions?.manual, "건");
  set("metric-caption-missed", metrics?.captions?.missed, "건");
  for (const mode of ["cut", "caption"]) {
    let seconds = metrics?.time?.[mode];
    if (reviewClock?.mode === mode) seconds = Math.max(seconds || 0, reviewClock.base + elapsedClock(reviewClock));
    $("metric-" + mode + "-time").textContent = seconds == null ? "—" : timecode(Math.floor(seconds)).split(".")[0];
    const label = mode === "cut" ? "컷" : "자막";
    $("measure-" + mode).textContent = label + " 검토 시간 " + (reviewClock?.mode === mode ? "정지" : "시작");
  }
  const capcut = metrics?.capcut;
  $("metric-capcut").hidden = !capcut;
  if (capcut) $("metric-capcut").textContent = "연결된 캡컷 저장본 · 다시 넣음 " +
    capcut.restored_seconds.toFixed(1) + "초 · 추가로 자름 " + capcut.trimmed_seconds.toFixed(1) + "초";
  $("measure-caption").disabled = Boolean(state.project?.review_only || captionBusy);
  const prior = metrics?.captions?.legacy;
  $("metrics-note").textContent = (state.project?.review_only ? "학습 검토 대기열의 검토 시간입니다." :
    "웹에서 저장한 컷 판정 기준 · 타이머는 이 탭이 보일 때만 측정 · 누락은 전체 자막에서 찾아 고치거나 제외한 줄") +
    (prior ? " · 이전 방식으로 저장된 수정 " + prior + "건은 분류 제외" : "");
}

async function refreshMetrics(project) {
  const version = ++metricVersion;
  try {
    const result = await request("/api/projects/" + project.id + "/metrics");
    if (state.project === project && version === metricVersion) {
      metrics = result;
      renderMetrics();
    }
  } catch (error) {
    if (state.project === project) $("metrics-note").textContent = "집계 불러오기 실패 · " + error.message;
  }
}

function saveReviewClock(clock) {
  if (!clock) return;
  const seconds = Math.floor(elapsedClock(clock));
  if (seconds <= clock.sent) return;
  clock.sent = seconds;
  const url = "/api/projects/" + clock.project.id + "/review-time";
  fetch(url, {...jsonPost({session:clock.id, mode:clock.mode, seconds}), keepalive:true})
    .then(async (response) => {
      if (!response.ok) throw new Error("검토 시간을 저장하지 못했습니다.");
      const totals = await response.json();
      if (state.project === clock.project && metrics) {
        for (const mode of ["cut","caption"]) metrics.time[mode] = Math.max(metrics.time[mode],totals[mode]);
        renderMetrics();
      }
    }).catch(() => { clock.sent = 0; });
}

function stopReviewClock() {
  if (!reviewClock) return;
  const clock = reviewClock;
  clock.elapsed = elapsedClock(clock);
  clock.since = null;
  reviewClock = null;
  saveReviewClock(clock);
  renderMetrics();
}

function toggleReviewClock(mode) {
  const project = state.project;
  if (!project) return;
  const alreadyRunning = reviewClock?.mode === mode;
  const nextBase = metrics?.time?.[mode] ?? 0;
  stopReviewClock();
  if (alreadyRunning) return;
  const id = Array.from(crypto.getRandomValues(new Uint8Array(16)), (value) =>
    value.toString(16).padStart(2,"0")).join("");
  reviewClock = {id, mode, project, elapsed:0, since:document.hidden ? null : performance.now(), base:nextBase, sent:0};
  lastClockSave = performance.now();
  renderMetrics();
}

for (const mode of ["cut","caption"]) {
  $("measure-" + mode).addEventListener("click", () => toggleReviewClock(mode));
}
function syncReviewClock() {
  const clock = reviewClock;
  if (!clock) return;
  clock.elapsed = elapsedClock(clock);
  clock.since = document.hidden || (clock.mode === "caption" && captionBusy) ? null : performance.now();
  saveReviewClock(clock);
  renderMetrics();
}

document.addEventListener("visibilitychange", syncReviewClock);
window.addEventListener("pagehide", () => saveReviewClock(reviewClock));
setInterval(() => {
  if (!reviewClock || document.hidden) return;
  if (performance.now() - lastClockSave >= 8000) {
    saveReviewClock(reviewClock);
    lastClockSave = performance.now();
  }
  renderMetrics();
}, 1000);

async function start() {
  renderSelection();
  renderQueue();
  try {
    const projects = await projectOptions();
    const requested = new URLSearchParams(location.search).get("project");
    const initial = projects.find((project) => project.id === requested)
      || projects.find((project) => project.id === "1113") || projects[0];
    if (initial) {
      await openProject(initial.id);
      if (new URLSearchParams(location.search).get("captions") === "1" && !initial.review_only) {
        $("start-captions").click();
      }
    } else reportFatal("검토할 프로젝트가 없습니다.");
  } catch (error) {
    reportFatal(error.message);
  }
}

$("project-picker").addEventListener("change", (event) => openProject(event.target.value));
$("pending-only").addEventListener("change", renderQueue);
for (const filter of document.querySelectorAll("[data-filter]")) {
  filter.addEventListener("click", () => changeFilter(filter.dataset.filter));
}
$("play-priority").addEventListener("click", () => {
  if (state.sequence) {
    state.sequence = false;
    video.pause();
    renderQueue();
    return;
  }
  const first = nextPriority();
  if (first) selectItem(first, true, true);
});
$("mode-source").addEventListener("click", () => changeMode("source"));
$("mode-exact").addEventListener("click", () => changeMode("exact"));
$("extend-before").addEventListener("click", () => extendContext("before"));
$("extend-after").addEventListener("click", () => extendContext("after"));
$("export").addEventListener("click", exportProject);
$("timeline-scrubber").addEventListener("input", (event) => showTimelinePosition(Number(event.target.value)));
$("timeline-scrubber").addEventListener("change", (event) => browseTimeline(Number(event.target.value)));
$("mode-model").addEventListener("click", () => changeMode("model"));
$("mode-capcut").addEventListener("click", () => changeMode("capcut"));
$("previous").addEventListener("click", () => navigate(-1));
$("next").addEventListener("click", () => navigate(1));
$("keep").addEventListener("click", () => save("keep"));
$("cut").addEventListener("click", () => save("cut"));
$("clear").addEventListener("click", () => save(null));
$("budget-preview-button").addEventListener("click", previewBudget);
$("budget-close").addEventListener("click", clearBudgetPreview);
$("budget-export").addEventListener("click", exportBudget);
document.addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest?.("input, select, textarea, [contenteditable]")) return;
  const key = event.code === "Space" ? " " : event.key.toLowerCase();
  const actions = {
    " ": togglePlayback, j: () => navigate(-1), l: cyclePlaybackRate,
    k: () => save("keep"), c: () => save("cut"),
  };
  const action = actions[key];
  if (typeof action === "function") {
    event.preventDefault();
    if (event.target === video) event.stopPropagation();
    if (!event.repeat) action();
  }
}, { capture: true });
$("playback-speed").addEventListener("click", cyclePlaybackRate);
start();

$("boundary").addEventListener("click", () => $("boundary-editor").hidden ? openBoundary() : closeBoundary());
$("boundary-preview").addEventListener("click", previewBoundary);
$("boundary-from-player").addEventListener("click", () => {
  $("boundary-start").value = exactTimecode(video.currentTime);
});
$("boundary-to-player").addEventListener("click", () => {
  $("boundary-end").value = exactTimecode(video.currentTime);
});
$("boundary-editor").addEventListener("submit", (event) => {
  event.preventDefault();
  const bounds = boundaryInput();
  if (bounds) save("boundary", bounds);
});
