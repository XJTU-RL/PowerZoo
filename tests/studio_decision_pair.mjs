import { test } from "node:test";
import assert from "node:assert/strict";
import { decisionPair, devicePairCSV } from "../studio/web/decision-pair.js";

function run(protocol = "r57") {
  const unit = {
    id: "pv1",
    kind: "pv",
    bus: "844",
    agent_id: "IEEE34/pv1",
    active: false,
    target_mw: 0,
    p_mw: 1.2,
    q_mvar: 0,
    terminal_p_mw: 1.19,
    terminal_q_mvar: 0,
  };
  const frames = [
    {
      t: 49.9,
      issued: 49.8,
      device: 49.9,
      receive: 50,
      sites: [
        {
          request: 1000,
          delivered: 311,
          devices: [unit, { ...unit, id: "pv2", terminal_p_mw: 50 }],
        },
      ],
    },
  ];
  frames.meta = { protocol };
  return { frames, label: "test" };
}
test("按站和设备编号对照，时钟分列，偏好不可选仍保留端口出力", () => {
  const a = run(),
    b = run();
  const site = b.frames[0].sites[0];
  site.devices[0].terminal_p_mw = 1;
  site.devices[0].terminal_q_mvar = null;
  site.devices[0].agent_id = null;
  site.delivered = 211;
  site.devices.reverse();
  const pair = decisionPair(a, b, 0, "0", "pv1");
  assert.match(pair.title, /IEEE34.*pv1.*844/);
  assert.equal(pair.left.clock, "49.8 s → 49.9 s → 50 s");
  assert.match(pair.left.preference, /无可选/);
  assert.equal(pair.right.preference, "规则执行");
  const rows = Object.fromEntries(pair.rows.map((row) => [row.key, row]));
  assert.equal(rows.order.x, 1);
  assert.equal(rows.target.delta, 0);
  assert.equal(rows.portP.x, 1.19);
  assert.equal(rows.setP.x, 1.2);
  assert.ok(Math.abs(rows.portP.delta + 0.19) < 1e-9);
  assert.equal(rows.portQ.delta, null);
  assert.ok(Math.abs(rows.pcc.delta + 0.1) < 1e-9);
});
test("旧设备不以设定补读回，R5.9 显示无功指令", () => {
  const a = run(undefined);
  delete a.frames.meta.protocol;
  a.frames[0].sites[0].raw = { mode: 2 };
  const legacy = decisionPair(a, a, 0, "0", "pv1");
  assert.equal(legacy.left.portP, null);
  assert.match(legacy.left.preference, /储能优先/);
  const r = run("r59");
  r.frames[0].sites[0].devices[0].target_mvar = -0.01;
  assert.equal(decisionPair(r, r, 0, "0", "pv1").left.targetQ, -0.01);
});
test("无配对、未选中设备、站点不符或接线及时间不同，隐藏对照", () => {
  const a = run(),
    b = run();
  assert.equal(decisionPair(a, null, 0, "0", "pv1"), null);
  for (const key of ["grid", "1"])
    assert.equal(decisionPair(a, b, 0, key, "pv1"), null);
  assert.equal(decisionPair(a, b, 0, "0", null), null);
  b.frames[0].t = 1;
  assert.equal(decisionPair(a, b, 0, "0", "pv1"), null);
  b.frames[0].t = 49.9;
  b.frames[0].sites[0].devices[0].bus = "001";
  assert.equal(decisionPair(a, b, 0, "0", "pv1"), null);
});

test("逐帧设备对照保留端口零值、缺测、站级实交与到账窗口", () => {
  const a = run(),
    b = run();
  for (const r of [a, b])
    Object.assign(r.frames.meta, {
      matrix: true,
      hold_s: 0.1,
      event: { start_s: 30, stop_s: 60 },
    });
  const unit = b.frames[0].sites[0].devices[0];
  unit.terminal_p_mw = 0;
  unit.terminal_q_mvar = null;
  b.frames[0].sites[0].delivered = 0;
  const [labels, line] = devicePairCSV(a, b, "0", "pv1").trim().split("\r\n");
  const cells = line.split(",");
  const fields = labels.split(",");
  assert.equal(fields.length, cells.length);
  const r = Object.fromEntries(fields.map((f, i) => [f, cells[i]]));
  assert.equal(r.execution_s, "49.9");
  assert.equal(r.receive_s, "50");
  assert.equal(r.window_weight_s, "0.1");
  assert.equal(r.comparison_unit_port_p_mw, "0");
  assert.equal(r.difference_unit_port_p_mw, "-1.19");
  assert.equal(r.difference_unit_port_q_mvar, "");
  assert.equal(r.difference_site_pcc_delta_mw, "-0.311");
  assert.equal(r.difference_unit_set_p_mw, "0");
  b.frames[0].receive = 60;
  assert.throws(() => devicePairCSV(a, b, "0", "pv1"), /时间轴/);
});
