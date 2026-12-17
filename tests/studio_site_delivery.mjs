import test from "node:test";
import assert from "node:assert/strict";
import { decisionSnapshot } from "../studio/web/decision-view.js";
import { decisionPair, devicePairCSV } from "../studio/web/decision-pair.js";

function run(delivered, preference) {
  const frames = [
    {
      t: 40.4,
      issued: 40.2,
      device: 40.4,
      receive: 40.5,
      sites: [
        {
          request: 1000,
          delivered,
          raw: { loss_mw: 0.027 },
          devices: [
            {
              id: "pv1",
              kind: "pv",
              bus: "844",
              preference_p: preference,
              preference_q: -0.03,
              target_mw: 0.08,
              terminal_p_mw: 1.2,
            },
          ],
        },
      ],
    },
  ];
  frames.meta = {
    protocol: "r59",
    matrix: true,
    hold_s: 0.1,
    event: { start_s: 30, stop_s: 60 },
  };
  return { frames, label: "test" };
}

test("窗口轨迹分别对照偏好、设备目标、端口读回与本站欠交超交", () => {
  const a = run(750, 0),
    b = run(1250, null);
  const { cards } = decisionSnapshot(a.frames, 0, "0", "pv1");
  assert.equal(Object.fromEntries(cards[1][2])["有功分配偏好"], "0");
  assert.equal(Object.fromEntries(cards[2][2])["本站欠交"], "0.25000 MW");
  const pair = decisionPair(a, b, 0, "0", "pv1");
  assert.equal(pair.left.prefP, 0);
  assert.equal(pair.left.prefQ, -0.03);
  assert.equal(pair.left.target, 0.08);
  assert.equal(pair.left.portP, 1.2);
  assert.equal(pair.left.loss, 0.027);
  assert.equal(pair.left.surplus, 0);
  assert.equal(pair.right.shortfall, 0);
  assert.equal(pair.right.surplus, 0.25);
  const [header, values] = devicePairCSV(a, b, "0", "pv1")
    .trim()
    .split("\r\n")
    .map((s) => s.split(","));
  const csv = Object.fromEntries(header.map((k, i) => [k, values[i]]));
  assert.equal(csv.reference_unit_preference_p, "0");
  assert.equal(csv.comparison_unit_preference_p, "");
  assert.equal(csv.difference_unit_preference_p, "");
  assert.equal(csv.difference_site_shortfall_mw, "-0.25");
  assert.equal(csv.difference_site_surplus_mw, "0.25");
  const missing = decisionPair(a, run(null, null), 0, "0", "pv1").right;
  assert.equal(missing.shortfall, null);
  assert.equal(missing.surplus, null);
});

test("微小端口读回与零有不同的显示", () => {
  const { frames } = run(750, 0);
  Object.assign(frames[0].sites[0].devices[0], {
    terminal_p_mw: 2e-6,
    terminal_q_mvar: 0,
  });
  const { cards } = decisionSnapshot(frames, 0, "0", "pv1");
  assert.match(JSON.stringify(cards), /2.000e-6 MW \/ 0.00000 Mvar/);
});
