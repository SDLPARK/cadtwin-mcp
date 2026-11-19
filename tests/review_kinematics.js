const path = require("path");
const A = process.argv[2];
const THREE = require(path.join(A, "three.min.js"));
const { bodyPoses } = require(path.join(A, "viewer.js"));
const close = (a, b, msg) => { if (Math.abs(a - b) > 1e-9) throw new Error(msg + ": " + a + " != " + b); };
const bodies = [{ name: "base" }, { name: "arm" }, { name: "slider" }, { name: "cup", detachable: true }];
const joints = [
  { name: "turn", type: "revolute", parent: "base", child: "arm", axis: [0, 0, 1], origin: [1, 0, 0] },
  { name: "slide", type: "prismatic", parent: "arm", child: "slider", axis: [1, 0, 0], origin: [0, 0, 0] },
];
let poses = bodyPoses(THREE, bodies, joints, { turn: Math.PI / 2, slide: 0.5 }, { cup: 1 }, 0.2);
let p = new THREE.Vector3(2, 0, 0).applyMatrix4(poses.arm);
close(p.x, 1, "arm x"); close(p.y, 1, "arm y"); close(p.z, 0, "arm z");
p = new THREE.Vector3(2, 0, 0).applyMatrix4(poses.slider);
close(p.x, 1, "slider x"); close(p.y, 1.5, "slider y");
p = new THREE.Vector3(0, 0, 0).applyMatrix4(poses.cup);
close(p.z, 0.2, "lift");
p = new THREE.Vector3(3, 4, 5).applyMatrix4(poses.base);
close(p.x, 3, "base fixed");
const carried = bodies.concat([{ name: "vial", detachable: true, support: "slider" }]);
poses = bodyPoses(THREE, carried, joints, { turn: Math.PI / 2, slide: 0.5 }, { vial: [0, 0, 0.3] }, 0.2);
p = new THREE.Vector3(2, 0, 0).applyMatrix4(poses.vial);
close(p.x, 1, "vial x"); close(p.y, 1.5, "vial y"); close(p.z, 0.3, "vial lift");
poses = bodyPoses(THREE, bodies, joints, {}, {}, 0.2);
for (const name of Object.keys(poses)) if (!poses[name].equals(new THREE.Matrix4())) throw new Error("zero pose " + name);
console.log("kinematics ok");
