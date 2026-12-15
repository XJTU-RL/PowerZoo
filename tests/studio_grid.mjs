import { test } from "node:test";
import assert from "node:assert/strict";
import { demo } from "../studio/web/holds.js";
import { demoGrid, parseGrid, gridAt } from "../studio/web/grid-data.js";

const raw = {
  schema: "powerzoo.ieee9.v1",
  source: "simulation",
  samples: [
    { t_s: 1, generators: { G1: { p_mw: 80, hz: 50 } }, flows: { "5-7": -10 } },
    {
      t_s: 3,
      generators: { G1: { p_mw: 84, hz: null } },
      flows: { "5-7": 10 },
    },
  ],
};
test("独立主网量测插值，保留零值，不补测或外推", () => {
  const data = parseGrid(raw);
  const row = gridAt(data, 2);
  assert.equal(row.generators.G1.p_mw, 82);
  assert.equal(row.generators.G1.hz, null);
  assert.equal(row.generators.G2.q_mvar, null);
  assert.equal(row.flows["5-7"], 0);
  assert.equal(row.flows["4-5"], null);
  assert.equal(gridAt(data, 1).generators.G1.hz, 50);
  assert.equal(gridAt(data, 3).flows["5-7"], 10);
  for (const t of [0, 4, NaN, null]) assert.equal(gridAt(data, t), null);
});
test("拒绝非数值、未知机组和逆序支路、时间重复", () => {
  for (const patch of [
    { t_s: 1 },
    { generators: { G4: {} } },
    { flows: { "7-5": 20 } },
    { generators: { G3: { hz: "50" } } },
    { flows: { "4-6": Infinity } },
  ]) {
    assert.throws(() =>
      parseGrid({ ...raw, samples: [raw.samples[0], { t_s: 2, ...patch }] }),
    );
  }
  assert.throws(() => parseGrid({ ...raw, source: "unknown" }));
});
test("24 帧演示逐节点有功守恒，真实回放不启用合成机组", () => {
  assert.equal(demoGrid({ t: 21 }), null);
  for (const f of demo()) {
    const row = demoGrid(f);
    assert.equal(row.demand_kw, f.sites.reduce((sum, s) => sum + s.request, 0));
    const net = Array(10).fill(0);
    for (const [key, mw] of Object.entries(row.flows)) {
      const [a, b] = key.split("-").map(Number);
      net[a] -= mw;
      net[b] += mw;
    }
    for (const i of [1, 2, 3]) net[i] += row.generators["G" + i].p_mw;
    [8, 6, 5].forEach((bus, i) => {
      net[bus] -=
        [100, 90 + row.disturbance_mw, 125][i] - f.sites[i].delivered / 1000;
    });
    assert.ok(net.every((v) => Math.abs(v) < 1e-9));
  }
});
