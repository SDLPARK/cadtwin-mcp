/* cadtwin contract review page (window.CADTWIN_REVIEW, three.js r147, MIT): tables, open questions and a
 * kinematic preview. Geometry is in package coordinates of the zero pose; each body's pose is one 4x4 matrix
 * from its joint chain. */
(function () {
  "use strict";

  // ---------- kinematics (no DOM; also used by the tests through module.exports) ----------
  function jointMatrix(THREE, joint, q) {
    const m = new THREE.Matrix4();
    if (!q) return m;
    const a = joint.axis;
    if (joint.type === "prismatic") return m.makeTranslation(a[0] * q, a[1] * q, a[2] * q);
    if (joint.type === "revolute" || joint.type === "continuous") {
      const o = joint.origin;
      const axis = new THREE.Vector3(a[0], a[1], a[2]).normalize();
      m.makeTranslation(o[0], o[1], o[2]);
      m.multiply(new THREE.Matrix4().makeRotationAxis(axis, q));
      return m.multiply(new THREE.Matrix4().makeTranslation(-o[0], -o[1], -o[2]));
    }
    return m; // fixed
  }

  // Pose of every body: W(child) = W(parent) * J(q); a detachable body rides on its support (body.support) and
  // moves by lifts[name]: a number raises it that many liftHeight along world z, [x, y, z] moves it (metres).
  function bodyPoses(THREE, bodies, joints, values, lifts, liftHeight) {
    const byChild = {}, body = {}, poses = {};
    joints.forEach(function (j) { byChild[j.child] = j; });
    bodies.forEach(function (b) { body[b.name] = b; });
    function visit(name, depth) {
      if (poses[name]) return poses[name];
      if (depth > 256) throw new Error("joint loop at " + name);
      const joint = byChild[name], b = body[name] || {};
      const k = joint && joint.mimic; // a follower stands at multiplier * its leader + offset
      const q = !joint ? 0 : k ? (values[k.joint] || 0) * (k.multiplier == null ? 1 : k.multiplier) + (k.offset || 0)
        : values[joint.name] || 0;
      let m = joint ? new THREE.Matrix4().multiplyMatrices(visit(joint.parent, depth + 1), jointMatrix(THREE, joint, q))
        : b.support && body[b.support] ? visit(b.support, depth + 1).clone() : new THREE.Matrix4();
      const lift = b.detachable && lifts[name];
      if (lift) {
        const v = Array.isArray(lift) ? lift : [0, 0, lift * liftHeight];
        m = new THREE.Matrix4().makeTranslation(v[0], v[1], v[2]).multiply(m);
      }
      poses[name] = m;
      return m;
    }
    bodies.forEach(function (b) { visit(b.name, 0); });
    return poses;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { jointMatrix: jointMatrix, bodyPoses: bodyPoses };
    return;
  }

  // ---------- page ----------
  const D = window.CADTWIN_REVIEW;
  // A capture script loaded before this one may set window.CADTWIN_CAPTURE; it then receives the 3D view
  // through CADTWIN_CAPTURE.attach(view) and draws the frames itself.
  const CAPTURE = window.CADTWIN_CAPTURE || null;
  const $ = function (id) { return document.getElementById(id); };
  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (attrs[k] === undefined || attrs[k] === null) return;
      if (k === "text") node.textContent = attrs[k];
      else if (k === "class") node.className = attrs[k];
      else node.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) node.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return node;
  }

  // Distinct colours: the default body (the rest of the model) is grey, the others step round the hue circle.
  const colours = {};
  let hueStep = 0;
  D.bodies.forEach(function (b) {
    if (b.default) { colours[b.name] = "#9aa1ab"; return; }
    const hue = (hueStep * 137.508 + 12) % 360;
    hueStep += 1;
    colours[b.name] = "hsl(" + hue.toFixed(1) + ",68%," + (hueStep % 2 ? 52 : 44) + "%)";
  });

  const movingJoints = D.joints.filter(function (j) { return j.type !== "fixed" && !j.mimic; });
  const detachables = D.bodies.filter(function (b) { return b.detachable; }).map(function (b) { return b.name; });
  const values = {}, lifts = {};
  function resetPose() {
    D.joints.forEach(function (j) { values[j.name] = 0; });
    Object.keys(lifts).forEach(function (k) { lifts[k] = 0; });
  }
  resetPose();
  let selected = null, hovered = null, moving = null, onlySpace = null, pulse = null;
  let picked = null, pickedItem = null, markedItem = null; // a question's bodies; the CAD change shown
  // Bodies carried by a body: it, its joint children and the bodies resting on them, recursively.
  function subtree(name) {
    const out = [name];
    for (let i = 0; i < out.length; i++) {
      D.joints.forEach(function (j) { if (j.parent === out[i] && out.indexOf(j.child) < 0) out.push(j.child); });
      D.bodies.forEach(function (b) { if (b.support === out[i] && out.indexOf(b.name) < 0) out.push(b.name); });
    }
    return out;
  }
  function focusSet() {
    if (hovered) return [hovered];
    if (selected) return [selected];
    if (picked && picked.length) return picked;
    return moving || [];
  }
  let view = null; // filled by start3d when WebGL works

  // ---------- formatting ----------
  function fmtJoint(j, v) {
    return j.type === "prismatic" ? (v * 1000).toFixed(1) + " mm" : (v * 180 / Math.PI).toFixed(1) + "°";
  }
  function fmtValue(v) {
    if (v === null || v === undefined) return "unknown";
    if (Array.isArray(v)) return "[" + v.map(fmtValue).join(", ") + "]";
    if (typeof v === "number") return String(+v.toPrecision(4));
    if (typeof v === "boolean") return v ? "yes" : "no";
    return typeof v === "object" ? JSON.stringify(v) : String(v);
  }
  function fmtAxis(a) { return "(" + a.map(function (v) { return String(+v.toFixed(3) || 0); }).join(", ") + ")"; }
  function swatch(name) { return el("span", { class: "sw", style: "background:" + (colours[name] || "#fff") }); }
  function statusCell(status) {
    return el("td", { class: status === "confirmed" ? "ok" : status === "pending" ? "warn" : "", text: status || "-" });
  }
  function table(id, headers, rows, empty) {
    const node = $(id);
    node.textContent = "";
    node.appendChild(el("thead", {}, [el("tr", {}, headers.map(function (h) {
      return el("th", { class: h.charAt(0) === "#" ? "n" : "", text: h.replace(/^#/, "") });
    }))]));
    const body = el("tbody");
    if (!rows.length) body.appendChild(el("tr", {}, [el("td", { class: "muted", colspan: headers.length, text: empty })]));
    rows.forEach(function (row) { body.appendChild(row); });
    node.appendChild(body);
  }
  function hoverOn(row, name) {
    row.addEventListener("mouseenter", function () { if (name) hover(name); });
    row.addEventListener("mouseleave", function () { hover(null); });
  }

  // ---------- header, questions, tables ----------
  function renderHeader() {
    $("h-title").textContent = D.package + (D.variant && D.variant !== "contract" ? " (" + D.variant + ")" : "");
    const meta = ["contract " + (D.version ? "v" + D.version : "(no version log)")];
    if (D.commit) meta.push("commit " + D.commit + (D.dirty ? " (uncommitted changes)" : ""));
    $("h-meta").textContent = meta.join(" · ");
    $("h-checks").className = D.checks_passed ? "ok" : "bad";
    $("h-checks").textContent = D.checks_passed ? "checks passed" : "checks failed: " + D.checks_failed.join(", ");
  }

  function renderInterview() {
    const list = $("questions");
    list.textContent = "";
    $("q-title").textContent = "Questions of this interview";
    $("q-count").textContent = "(" + D.interview.length + ", numbered as in the terminal; click to show)";
    list.style.listStyle = "none";
    list.style.paddingLeft = "0";
    D.interview.forEach(function (q) {
      const row = el("li", { class: pickedItem === q.n ? "sel" : "", style: "cursor:pointer" }, [
        el("b", { text: q.n + ". " }), q.text || "", el("div", { class: "muted" }, [
          (q.part === "kinematics" ? "kinematics" : "dynamics, optional") + " · ", el("code", { text: q.id || "" }),
          q.bodies.length ? " · " + q.bodies.join(", ") : ""])]);
      row.addEventListener("click", function () {
        pickedItem = pickedItem === q.n ? null : q.n;
        picked = pickedItem === null ? null : q.bodies;
        selected = null;
        renderInterview();
        if (view) view.highlight();
      });
      list.appendChild(row);
    });
  }

  function renderChanges() {
    const changes = D.cad_changes;
    if (!changes || !changes.items.length) { $("changes-box").style.display = "none"; return; }
    $("ch-count").textContent = "(" + changes.items.length + (changes.compared ? ", compared with the CAD before" : "") +
      "; click to show where)";
    const list = $("changes");
    list.textContent = "";
    changes.items.forEach(function (c, index) {
      const row = el("li", { class: markedItem === index ? "sel" : "", style: "cursor:pointer" }, [
        el("b", { class: c.described ? "" : "warn", text: (c.name || "change") + (c.change ? " (" + c.change + ")" : "") }),
        c.note ? el("div", { text: c.note }) : null,
        c.estimate ? el("div", { class: "muted", text: "estimated: " + c.estimate }) : null,
        c.parts.length ? el("div", { class: "muted", text: "parts: " + c.parts.join(", ") }) : null]);
      row.addEventListener("click", function () {
        markedItem = markedItem === index ? null : index;
        renderChanges();
        if (view) view.showMarks(markedItem === null ? [] : c.boxes);
        $("caption").textContent = markedItem === null ? "" : (c.name || "change");
      });
      list.appendChild(row);
    });
  }

  function renderQuestions() {
    if (D.interview) { renderInterview(); return; }
    const list = $("questions");
    list.textContent = "";
    $("q-count").textContent = "(" + D.questions.length + ")";
    if (!D.questions.length) { list.style.listStyle = "none"; list.style.paddingLeft = "0"; }
    if (!D.questions.length) list.appendChild(el("li", { class: "muted", text: "None." }));
    D.questions.forEach(function (q) {
      const current = q.current || {};
      const value = fmtValue(current.value);
      const status = current.status && current.status !== value ? " (" + current.status + ")" : "";
      list.appendChild(el("li", {}, [q.text, el("div", { class: "muted" }, [
        el("code", { text: q.id }), " · now: " + value + status])]));
    });
  }

  function renderJoints() {
    $("j-count").textContent = "(" + movingJoints.length + " moving)";
    const rows = [];
    D.joints.forEach(function (j) {
      const limits = j.type === "fixed" ? el("span", { class: "muted", text: "-" })
        : j.type === "continuous" ? el("span", { text: "none" })
        : j.limits ? el("span", { text: fmtJoint(j, j.limits[0]) + " … " + fmtJoint(j, j.limits[1]) })
        : el("span", { class: "warn", text: "pending" });
      const row = el("tr", { "data-body": j.child }, [
        el("td", { title: j.evidence.join("\n") || null }, [swatch(j.child), j.name]),
        el("td", {}, [j.type, j.actuated == null ? null
          : el("span", { class: "tag", text: j.actuated ? "actuated" : "passive" }),
          j.mimic ? el("span", { class: "tag", text: "follows " + j.mimic.joint }) : null]),
        el("td", { text: j.type === "fixed" ? "-" : fmtAxis(j.axis) }),
        el("td", {}, [limits]), statusCell(j.status)]);
      hoverOn(row, j.child);
      rows.push(row);
      if (j.type === "fixed" || j.mimic) return;
      const value = el("span", { "data-joint-value": j.name, text: fmtJoint(j, values[j.name]) });
      const slider = el("input", { type: "range", min: String(j.lower), max: String(j.upper),
        step: String((j.upper - j.lower) / 400), value: String(values[j.name]), "data-joint": j.name,
        title: j.assumed_range ? "limits pending: preview range " + fmtJoint(j, j.lower) + " … " + fmtJoint(j, j.upper) : null });
      slider.addEventListener("input", function () {
        stopPlayer();
        values[j.name] = parseFloat(slider.value);
        value.textContent = fmtJoint(j, values[j.name]);
        $("caption").textContent = j.name + " (" + j.type + ")";
        redraw();
      });
      const sliderRow = el("tr", { class: "slider" }, [el("td", { colspan: 5 }, [slider, value])]);
      hoverOn(sliderRow, j.child);
      rows.push(sliderRow);
    });
    table("joints", ["Joint", "Type", "Axis", "Limits", "Status"], rows, "No joints.");
  }

  function renderBodies() {
    $("b-count").textContent = "(" + D.bodies.length + ")";
    table("bodies", ["Body", "Status", "#Leaves", "#Mass (kg)"], D.bodies.map(function (b) {
      const tags = [b.default ? "default" : "", b.detachable ? "detachable" : ""].filter(Boolean).join(", ");
      const warn = (b.stability || []).join("; ");
      const names = b.leaf_names.join(", ") + (b.leaves > b.leaf_names.length ? ", …" : "");
      const row = el("tr", { "data-body": b.name, class: selected === b.name ? "sel" : "" }, [
        el("td", { title: b.evidence.join("\n") || null }, [swatch(b.name), b.name,
          tags ? el("span", { class: "tag", text: tags }) : null,
          warn ? el("div", { class: "warn", text: warn }) : null]),
        statusCell(b.status), el("td", { class: "n", title: names, text: String(b.leaves) }),
        el("td", { class: "n", text: b.mass_kg == null ? "-" : String(+b.mass_kg.toPrecision(3)) })]);
      row.addEventListener("click", function () { select(b.name); });
      hoverOn(row, b.name);
      return row;
    }), "No bodies.");
  }

  function renderSpaces() {
    const failed = D.spaces.filter(function (s) { return !s.passed; }).length;
    $("s-count").textContent = "(" + D.spaces.length + (failed ? ", " + failed + " failed" : "") + ")";
    table("spaces", ["Space", "Kind", "Body", "Result"], D.spaces.map(function (s, index) {
      const result = s.passed ? el("td", { class: "ok", text: "pass" })
        : el("td", { class: "bad", text: "fail " + (s.failed_probes || 0) + "/" + s.probes });
      const row = el("tr", { "data-body": s.body, class: onlySpace === index ? "sel" : "" }, [
        el("td", { title: s.basis || null, text: s.name }), el("td", { text: s.kind }),
        el("td", { text: s.body || "-" }), result]);
      row.addEventListener("click", function () {
        onlySpace = onlySpace === index ? null : index;
        renderSpaces();
        if (view) view.showSpaces();
      });
      hoverOn(row, s.body);
      return row;
    }), "None declared.");
  }

  function renderAll() {
    renderHeader();
    renderChanges();
    renderQuestions();
    renderJoints();
    renderBodies();
    renderSpaces();
    const list = $("assumptions");
    list.textContent = "";
    (D.assumptions.length ? D.assumptions : ["None."]).forEach(function (text) { list.appendChild(el("li", { text: text })); });
    const pieces = D.collision_pieces;
    $("c-note").textContent = pieces.shown < pieces.total ? "(" + pieces.shown + " of " + pieces.total + " pieces drawn)" : "";
    if (!detachables.length) $("lift-box").style.display = "none";
  }

  function select(name) {
    selected = selected === name ? null : name;
    document.querySelectorAll("#bodies tbody tr").forEach(function (row) {
      row.classList.toggle("sel", !!selected && row.getAttribute("data-body") === selected);
    });
    if (view) view.highlight();
  }
  function hover(name) { hovered = name; if (view) view.highlight(); }
  function redraw() { if (view) view.invalidate(); }

  // ---------- Play all: each moving joint to its upper end, its lower end and back; then the detachables ----------
  // A detachable comes out along its removal plan (review data: a search for a straight line, or a lift and a
  // slide, on the collision pieces), with the plan's joint opened first; ?detachables=mark leaves the
  // detachables in place and marks them.
  const player = { on: false, step: 0, t0: 0, list: [] };
  const SEGMENT = 3.2; // seconds per joint
  const REMOVAL = 1.5 * SEGMENT; // seconds per removal
  const MODE = /[?&]detachables=mark(&|$)/.test(location.search) ? "mark" : "extract";
  const jointByName = {}, supportOf = {};
  D.joints.forEach(function (j) { jointByName[j.name] = j; });
  D.bodies.forEach(function (b) { if (b.support) supportOf[b.name] = b.support; });
  // Detachables with the same joint state and direction come out together; last steps mark those without a path
  // and those whose search ran out of time.
  function removalSteps() {
    const groups = [], byKey = {};
    ((D.removal || {}).plans || []).forEach(function (p) {
      const key = p.direction ? JSON.stringify([p.joint_state, p.direction, p.then && p.then.direction])
        : p.timed_out ? "time" : "none";
      if (!byKey[key]) groups.push(byKey[key] = { removal: [], seconds: p.direction ? REMOVAL : SEGMENT });
      byKey[key].removal.push(p);
    });
    const last = [byKey.none, byKey.time].filter(Boolean);
    return groups.filter(function (g) { return last.indexOf(g) < 0; }).concat(last);
  }
  function steps() {
    const list = movingJoints.map(function (j) { return { joint: j, seconds: SEGMENT }; });
    if (!detachables.length) return list;
    return list.concat(MODE === "mark" ? [{ mark: detachables.slice(), seconds: SEGMENT }] : removalSteps());
  }
  function duration(list) { return list.reduce(function (sum, step) { return sum + step.seconds; }, 0); }
  // The step s seconds into the list, with its phase 0..1; null past the end.
  function stepAt(list, s) {
    for (let i = 0; i < list.length; i++) {
      if (s < list[i].seconds) return { index: i, phase: Math.max(s, 0) / list[i].seconds };
      s -= list[i].seconds;
    }
    return null;
  }
  function showJoint(j) {
    const slider = document.querySelector('[data-joint="' + j.name + '"]');
    const value = document.querySelector('[data-joint-value="' + j.name + '"]');
    if (slider) slider.value = String(values[j.name]);
    if (value) value.textContent = fmtJoint(j, values[j.name]);
  }
  function startPlayer(list, removalOnly) {
    if (!list.length) return;
    resetPose();
    $("t-lift").checked = !!removalOnly;
    player.on = true; player.step = -1; player.t0 = performance.now(); player.list = list;
    $("play").textContent = "Stop";
  }
  function stopPlayer() {
    if (!player.on) return;
    player.on = false;
    moving = null;
    pulse = null;
    resetPose();
    movingJoints.forEach(showJoint);
    $("t-lift").checked = false;
    $("play").textContent = "Play all";
    $("caption").textContent = "";
    if (view) view.highlight();
  }
  function ease(x) { x = Math.min(Math.max(x, 0), 1); return 0.5 - 0.5 * Math.cos(Math.PI * x); }
  function names(list) {
    return list.length <= 3 ? list.join(", ") : list.slice(0, 2).join(", ") + " and " + (list.length - 2) + " more";
  }
  function axisName(d) { return (d[0] + d[1] + d[2] > 0 ? "+" : "-") + "XYZ".charAt(d[0] ? 0 : d[1] ? 1 : 2); }
  // The offset of a plan's body at fraction u (0..1) of its path: one line, or a lift and then a slide.
  function along(p, u) {
    const legs = [[p.direction, p.distance]].concat(p.then ? [[p.then.direction, p.then.distance]] : []);
    let left = u * legs.reduce(function (sum, leg) { return sum + leg[1]; }, 0);
    const v = [0, 0, 0];
    legs.forEach(function (leg) {
      const d = Math.min(left, leg[1]);
      left -= d;
      for (let i = 0; i < 3; i++) v[i] += leg[0][i] * d;
    });
    return v;
  }
  function ridesOn(name, others) { // true when the body hangs on one of others through supports or joints
    const seen = {};
    for (let b = name; b && !seen[b];) {
      seen[b] = true;
      b = supportOf[b] || (D.joints.filter(function (j) { return j.child === b; })[0] || {}).parent;
      if (others.indexOf(b) >= 0) return true;
    }
    return false;
  }
  // The pose of one Play-all step at phase 0..1 from the zero pose (shared with a capture script); returns its
  // caption. A removal: 0-0.2 the joint opens, 0.2-0.4 out, 0.4-0.6 pause, 0.6-0.8 back, 0.8-1 the joint closes.
  function applyStep(step, phase) {
    pulse = null;
    if (step.joint) {
      const wave = Math.sin(phase * 2 * Math.PI); // 0 → +1 → 0 → -1 → 0
      const j = step.joint;
      values[j.name] = wave >= 0 ? wave * j.upper : -wave * j.lower;
      if (j.type === "prismatic") values[j.name] = j.lower + (j.upper - j.lower) * Math.abs(wave);
      moving = subtree(j.child);
      return j.name + " (" + j.type + ", " + fmtJoint(j, values[j.name]) + ")";
    }
    const bodies = step.mark || step.removal.map(function (p) { return p.body; });
    const first = step.removal && step.removal[0];
    if (!first || !first.direction) {
      pulse = { bodies: bodies, level: 0.5 - 0.5 * Math.cos(phase * 6 * Math.PI) };
      moving = bodies.slice();
      return names(bodies) + (!first ? ": detachable, shown in place" : first.timed_out
        ? ": removal search ran out of time" : ": no straight removal path found");
    }
    const open = ease(phase / 0.2) * (1 - ease((phase - 0.8) / 0.2));
    const out = ease((phase - 0.2) / 0.2) * (1 - ease((phase - 0.6) / 0.2));
    const opened = Object.keys(first.joint_state).filter(function (name) { return jointByName[name]; });
    moving = [];
    step.removal.forEach(function (p) {
      moving = moving.concat(subtree(p.body));
      if (ridesOn(p.body, bodies)) return; // carried out by another body of this step
      lifts[p.body] = along(p, out);
    });
    opened.forEach(function (name) {
      values[name] = first.joint_state[name] * open;
      moving = moving.concat(subtree(jointByName[name].child));
    });
    const at = opened.map(function (name) { return name + " at " + fmtJoint(jointByName[name], first.joint_state[name]); });
    return names(bodies) + ": out along " + axisName(first.direction) +
      (first.then ? ", then " + axisName(first.then.direction) : "") + (at.length ? " with " + at.join(", ") : "");
  }
  function stepJoints(step) {
    if (step.joint) return [step.joint];
    const first = step.removal && step.removal[0];
    return first && first.joint_state ? Object.keys(first.joint_state).map(function (n) { return jointByName[n]; }).filter(Boolean) : [];
  }
  function tickPlayer(now) {
    const at = stepAt(player.list, (now - player.t0) / 1000);
    if (!at) { stopPlayer(); return; }
    const step = player.list[at.index];
    resetPose();
    $("caption").textContent = applyStep(step, at.phase);
    if (at.index !== player.step) { movingJoints.forEach(showJoint); player.step = at.index; }
    stepJoints(step).forEach(showJoint);
  }

  // ---------- 3D ----------
  function decode(text, kind) {
    const bin = atob(text);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return kind === "f32" ? new Float32Array(bytes.buffer) : kind === "u16" ? new Uint16Array(bytes.buffer)
      : new Uint32Array(bytes.buffer);
  }
  function geometry(THREE, data) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(decode(data.p, "f32"), 3));
    g.setIndex(new THREE.BufferAttribute(decode(data.i, data.it), 1));
    g.computeBoundingBox();
    return g;
  }
  function noView() {
    $("view").appendChild(el("p", { class: "muted", style: "padding:16px", text: "3D view unavailable (no WebGL)." }));
  }

  function start3d() {
    const THREE = window.THREE;
    const host = $("view");
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: !!CAPTURE });
    } catch (e) {
      noView();
      return null;
    }
    renderer.setPixelRatio(CAPTURE ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0xf3f5f8);
    host.insertBefore(renderer.domElement, host.firstChild);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(38, 1, 0.001, 1000);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x8a94a3, 0.75));
    const sun = new THREE.DirectionalLight(0xffffff, 0.65);
    camera.add(sun);
    sun.position.set(0.4, 0.6, 1);
    scene.add(camera);

    const groups = {}, materials = {}, visualMeshes = [], collisionMeshes = [];
    const box = new THREE.Box3();
    D.bodies.forEach(function (b) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      group.userData.body = b.name;
      scene.add(group);
      groups[b.name] = group;
      const material = new THREE.MeshStandardMaterial({ color: new THREE.Color(colours[b.name]), flatShading: true,
        roughness: 0.85, metalness: 0.05, side: THREE.DoubleSide });
      materials[b.name] = material;
      if (b.visual) {
        const g = geometry(THREE, b.visual);
        box.union(g.boundingBox);
        const mesh = new THREE.Mesh(g, material);
        mesh.userData.body = b.name;
        group.add(mesh);
        visualMeshes.push(mesh);
      }
      if (b.collision) {
        const g = geometry(THREE, b.collision);
        if (!b.visual) box.union(g.boundingBox);
        const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: new THREE.Color(colours[b.name]),
          wireframe: true, transparent: true, opacity: 0.6 }));
        mesh.visible = false;
        group.add(mesh);
        collisionMeshes.push(mesh);
      }
    });
    if (box.isEmpty()) box.set(new THREE.Vector3(-0.1, -0.1, -0.1), new THREE.Vector3(0.1, 0.1, 0.1));
    const centre = box.getCenter(new THREE.Vector3());
    const size = Math.max(box.getSize(new THREE.Vector3()).length(), 1e-3);
    const liftHeight = 0.25 * size;

    // Joint axes ride on the parent body.
    const axisGroups = movingJoints.map(function (j) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      const origin = new THREE.Vector3(j.origin[0], j.origin[1], j.origin[2]);
      const direction = new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize();
      const length = 0.18 * size;
      group.add(new THREE.ArrowHelper(direction, origin.clone().addScaledVector(direction, -0.35 * length), length * 1.35,
        j.type === "prismatic" ? 0x7b3fb0 : 0x1d2330, 0.18 * length, 0.09 * length));
      group.userData.parent = j.parent;
      scene.add(group);
      return group;
    });

    // Functional-space probes ride on their body: red must stay empty, green support, black failed.
    const spaceGroups = D.spaces.map(function (s) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      group.userData.body = s.body;
      const dot = 0.006 * size;
      function points(list, colour, sizeFactor) {
        if (!list.length) return;
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.Float32BufferAttribute([].concat.apply([], list), 3));
        group.add(new THREE.Points(g, new THREE.PointsMaterial({ color: colour, size: dot * sizeFactor, sizeAttenuation: true })));
      }
      points(s.points, s.kind === "void" ? 0xd62728 : 0x2ca02c, 1);
      points(s.bad_points, 0x000000, 2.2);
      scene.add(group);
      return group;
    });
    function showSpaces() {
      const on = $("t-spaces").checked;
      spaceGroups.forEach(function (g, index) { g.visible = on && (onlySpace === null || onlySpace === index); });
      invalidate();
    }

    const grid = new THREE.GridHelper(size * 2, 20, 0xc5ccd6, 0xdde2e9);
    grid.rotation.x = Math.PI / 2;
    grid.position.set(centre.x, centre.y, box.min.z);
    scene.add(grid);
    const triad = new THREE.AxesHelper(0.12 * size); // x red, y green, z blue
    triad.position.set(box.min.x, box.min.y, box.min.z);
    scene.add(triad);

    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.target.copy(centre);
    controls.enableDamping = false;
    camera.near = size / 2000;
    camera.far = size * 50;
    camera.position.copy(centre).add(new THREE.Vector3(1.1, -1.4, 0.9).normalize().multiplyScalar(size * 1.25));
    camera.updateProjectionMatrix();
    controls.update();

    let dirty = true;
    const invalidate = function () { dirty = true; };
    controls.addEventListener("change", invalidate);

    // CAD change boxes (package frame, zero pose)
    const marks = new THREE.Group();
    scene.add(marks);
    function showMarks(boxes) {
      while (marks.children.length) marks.remove(marks.children[0]);
      const all = new THREE.Box3();
      (boxes || []).forEach(function (b) {
        const one = new THREE.Box3(new THREE.Vector3(b[0][0], b[0][1], b[0][2]), new THREE.Vector3(b[1][0], b[1][1], b[1][2]));
        one.expandByScalar(0.002 * size);
        marks.add(new THREE.Box3Helper(one, 0xe8590c));
        all.union(one);
      });
      if (!all.isEmpty()) {
        const target = all.getCenter(new THREE.Vector3());
        camera.position.add(target.clone().sub(controls.target));
        controls.target.copy(target);
        controls.update();
      }
      invalidate();
    }

    function pose() {
      const poses = bodyPoses(THREE, D.bodies, D.joints, values, lifts, liftHeight);
      Object.keys(groups).forEach(function (name) { groups[name].matrix.copy(poses[name]); groups[name].matrixWorldNeedsUpdate = true; });
      axisGroups.forEach(function (g) { g.matrix.copy(poses[g.userData.parent] || new THREE.Matrix4()); g.matrixWorldNeedsUpdate = true; });
      spaceGroups.forEach(function (g) { g.matrix.copy(poses[g.userData.body] || new THREE.Matrix4()); g.matrixWorldNeedsUpdate = true; });
    }

    let lastFocus = "";
    function highlight() {
      const focus = focusSet();
      const level = pulse ? Math.round(pulse.level * 20) / 20 : -1; // a pulse glows orange
      const key = focus.join("|") + "#" + level;
      if (key === lastFocus) return;
      lastFocus = key;
      Object.keys(materials).forEach(function (name) {
        const m = materials[name];
        const on = focus.indexOf(name) >= 0;
        const dim = focus.length > 0 && !on;
        m.transparent = dim;
        m.opacity = dim ? 0.2 : 1;
        m.depthWrite = !dim;
        m.emissive.setHex(on ? 0x262626 : 0x000000);
        if (pulse && pulse.bodies.indexOf(name) >= 0) m.emissive.setRGB(0.85 * level, 0.4 * level, 0);
        m.needsUpdate = true;
      });
      invalidate();
    }

    function resize() {
      const w = host.clientWidth, h = host.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(h, 1);
      camera.updateProjectionMatrix();
      invalidate();
    }
    window.addEventListener("resize", resize);

    // Click (without dragging) selects the body under the pointer.
    const raycaster = new THREE.Raycaster();
    let down = null;
    renderer.domElement.addEventListener("pointerdown", function (e) { down = [e.clientX, e.clientY]; });
    renderer.domElement.addEventListener("pointerup", function (e) {
      if (!down || Math.abs(e.clientX - down[0]) + Math.abs(e.clientY - down[1]) > 4) return;
      const rect = renderer.domElement.getBoundingClientRect();
      raycaster.setFromCamera(new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1), camera);
      const hit = raycaster.intersectObjects(visualMeshes, false)[0];
      const name = hit ? hit.object.userData.body : null;
      if (name || selected) select(name || selected); // the same body or empty space clears the selection
      const row = name && document.querySelector('#bodies tr[data-body="' + name.replace(/"/g, '\\"') + '"]');
      if (row) row.scrollIntoView({ block: "nearest" });
    });

    // The name of the hovered, selected or moving body, at its box centre.
    const label = $("label");
    function placeLabel() {
      const focus = focusSet()[0];
      if (!focus || !groups[focus] || !groups[focus].children.length) { label.style.display = "none"; return; }
      const b = groups[focus].children[0].geometry.boundingBox;
      const p = b.getCenter(new THREE.Vector3()).applyMatrix4(groups[focus].matrix).project(camera);
      if (p.z > 1) { label.style.display = "none"; return; }
      label.textContent = focus;
      label.style.left = ((p.x + 1) / 2 * host.clientWidth) + "px";
      label.style.top = ((1 - p.y) / 2 * host.clientHeight) + "px";
      label.style.display = "block";
    }

    function loop(now) {
      if (player.on) {
        tickPlayer(now);
        highlight();
        dirty = true;
      }
      if (dirty) {
        pose();
        renderer.render(scene, camera);
        placeLabel();
        dirty = false;
      }
      requestAnimationFrame(loop);
    }

    $("t-collision").addEventListener("change", function (e) {
      collisionMeshes.forEach(function (m) { m.visible = e.target.checked; });
      invalidate();
    });
    $("t-spaces").addEventListener("change", showSpaces);

    resize();
    requestAnimationFrame(loop);
    if (CAPTURE) {
      CAPTURE.attach({ THREE: THREE, D: D, el: el, $: $, bodyPoses: bodyPoses, groups: groups, camera: camera,
        controls: controls, renderer: renderer, scene: scene, triad: triad, liftHeight: liftHeight, values: values,
        lifts: lifts, steps: steps, applyStep: applyStep, SEGMENT: SEGMENT, duration: duration, stepAt: stepAt,
        pose: pose, highlight: highlight, placeLabel: placeLabel,
        clearFocus: function () { moving = null; selected = null; hovered = null; pulse = null; },
        clean: function () { dirty = false; } });
    }
    return { invalidate: invalidate, highlight: highlight, showSpaces: showSpaces, showMarks: showMarks };
  }

  // ---------- wiring ----------
  $("play").addEventListener("click", function () {
    if (player.on) stopPlayer();
    else startPlayer(steps(), false);
    redraw();
  });
  $("t-lift").addEventListener("change", function (e) { // the removals alone, one after another
    const on = e.target.checked;
    stopPlayer();
    if (on) startPlayer(removalSteps(), true);
    redraw();
  });
  $("reset").addEventListener("click", function () {
    $("t-lift").checked = false;
    stopPlayer();
    resetPose();
    movingJoints.forEach(showJoint);
    moving = null;
    $("caption").textContent = "";
    if (selected) select(selected);
    onlySpace = null;
    renderSpaces();
    if (view) { view.showSpaces(); view.highlight(); }
    redraw();
  });

  renderAll();
  if (window.THREE && window.THREE.OrbitControls) view = start3d();
  else noView();
})();
