/* cadtwin-eval review-video: a video mode for the review page. Loaded before viewer.js; with ?video=1 the 3D
 * view fills the window and window.cadtwinVideo.renderAt(t) draws the frame at time t (Play all, a title, captions
 * and a closing card). viewer.js hands over its 3D view through window.CADTWIN_CAPTURE.attach. */
(function () {
  "use strict";
  if (!/[?&]video=1(&|$)/.test(location.search)) return;
  document.body.classList.add("video");

  const FOOT = "Kinematic preview, not a physics simulation. Unknown joint limits use an assumed preview range " +
    "(revolute ±30°, prismatic 0–50 mm); continuous joints turn once.";
  const MARK = /[?&]detachables=mark(&|$)/.test(location.search);

  window.CADTWIN_CAPTURE = { attach: function (view) {
    const THREE = view.THREE, D = view.D, el = view.el, $ = view.$, bodyPoses = view.bodyPoses;
    const groups = view.groups, camera = view.camera, controls = view.controls, renderer = view.renderer;
    const scene = view.scene, triad = view.triad, liftHeight = view.liftHeight, values = view.values;
    const lifts = view.lifts, steps = view.steps, applyStep = view.applyStep, stepAt = view.stepAt;
    const pose = view.pose, highlight = view.highlight, placeLabel = view.placeLabel;
    let fitInfo = null;
    setupVideo();

    // Frame the camera on everything the video will show: the zero pose, both ends of every joint and the lift.
    function fitVideoCamera(list) {
      const all = new THREE.Box3();
      const corners = [];
      function include() {
        const poses = bodyPoses(THREE, D.bodies, D.joints, values, lifts, liftHeight);
        D.bodies.forEach(function (b) {
          groups[b.name].children.forEach(function (m) {
            if (!m.visible || !m.geometry || !m.geometry.boundingBox) return;
            const box = m.geometry.boundingBox;
            [box.min.x, box.max.x].forEach(function (x) { [box.min.y, box.max.y].forEach(function (y) {
              [box.min.z, box.max.z].forEach(function (z) {
                const point = new THREE.Vector3(x, y, z).applyMatrix4(poses[b.name]);
                corners.push(point);
                all.expandByPoint(point);
              }); }); });
          });
        });
      }
      include();
      list.forEach(function (step) {
        [0.25, 0.5, 0.75].forEach(function (phase) {
          D.joints.forEach(function (j) { values[j.name] = 0; });
          Object.keys(lifts).forEach(function (k) { lifts[k] = 0; });
          applyStep(step, phase);
          include();
        });
      });
      D.joints.forEach(function (j) { values[j.name] = 0; });
      Object.keys(lifts).forEach(function (k) { lifts[k] = 0; });
      view.clearFocus();
      if (all.isEmpty()) return;
      // Closest camera distance (same view direction) at which the corners of every body's box, in every pose
      // shown, stay inside the frame, below the title and above the caption (screen coordinates -1..1).
      const centre = all.getCenter(new THREE.Vector3());
      const span = all.getSize(new THREE.Vector3()).length();
      const direction = camera.position.clone().sub(controls.target).normalize();
      function fits(distance) {
        camera.position.copy(centre).addScaledVector(direction, distance);
        camera.near = distance / 1000;
        camera.far = distance * 20 + span;
        camera.lookAt(centre);
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld();
        return corners.every(function (c) {
          const p = c.clone().project(camera);
          return p.z < 1 && Math.abs(p.x) <= 0.92 && p.y <= 0.74 && p.y >= -0.66;
        });
      }
      let low = 0.05 * span, high = 20 * span;
      for (let i = 0; i < 40; i++) { const mid = (low + high) / 2; if (fits(mid)) high = mid; else low = mid; }
      fits(high);
      controls.target.copy(centre);
      controls.update();
      fitInfo = { box_min: all.min.toArray(), box_max: all.max.toArray(), distance: high, span: span };
    }

    function setupVideo() {
      const list = steps();
      const jointSteps = list.filter(function (s) { return s.joint; }).length;
      const INTRO = 1.5, OUTRO = 1.0, CREDITS = D.credits && D.credits.length ? 6.0 : 0;
      const total = INTRO + view.duration(list) + OUTRO + CREDITS;
      fitVideoCamera(list);
      triad.visible = false;
      const title = $("v-title");
      title.textContent = D.title || D.package;
      title.appendChild(el("small", { text: "Rigid-body contract: kinematic preview · " + D.counts.bodies +
        " rigid bodies · " + D.counts.joints + " moving joints · " +
        (D.version ? "contract version " + D.version + ", " : "") + (D.confirmed ? "confirmed" : "draft") }));
      $("v-foot").textContent = FOOT + (D.simplified && D.simplified.length
        ? " " + D.simplified.length + " vendor assemblies or parts are drawn as simple boxes here." : "") +
        (!MARK && D.bodies.some(function (b) { return b.detachable; })
          ? " Detachable bodies leave along a straight line, or a lift and a slide, found free in the collision shapes." : "");
      const card = $("v-credits");
      card.appendChild(el("h2", { text: "Credits" }));
      (D.credits || []).forEach(function (line) { card.appendChild(el("p", { text: line })); });
      window.cadtwinVideo = {
        duration: total,
        fit: fitInfo,
        renderAt: function (t) {
          D.joints.forEach(function (j) { values[j.name] = 0; });
          Object.keys(lifts).forEach(function (k) { lifts[k] = 0; });
          view.clearFocus();
          let caption = "";
          const s = t - INTRO;
          const at = s >= 0 ? stepAt(list, s) : null;
          if (at) {
            const step = list[at.index];
            caption = (step.joint ? "Joint " + (at.index + 1) + " of " + jointSteps + " · " : "") +
              applyStep(step, at.phase);
          }
          const credits = CREDITS > 0 && t >= total - CREDITS;
          card.style.display = credits ? "block" : "none";
          $("v-caption").textContent = credits ? "" : caption.charAt(0).toUpperCase() + caption.slice(1);
          highlight();
          pose();
          renderer.render(scene, camera);
          placeLabel();
          view.clean();
          return new Promise(function (resolve) { requestAnimationFrame(function () { requestAnimationFrame(resolve); }); });
        },
      };
    }
  } };
})();
