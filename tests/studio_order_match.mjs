import { test } from "node:test";
import assert from "node:assert/strict";
import { incompatibility } from "../studio/web/experiment-diff.js";

function frames(protocol = "r511") {
  const rows = [0, 1, 2].map((t) => ({
    t,
    sites: [0, 100, 200].map((request) => ({ request, delivered: 10 })),
  }));
  rows.meta = { protocol, seed: 42, matrix: true };
  return rows;
}

test("同订单对照允许零订单和实交差异，拒绝总量相同的站间改派", () => {
  const a = frames(),
    b = frames();
  b[1].sites[0].delivered = 0;
  assert.equal(incompatibility(a, b), "");
  b[2].sites[1].request++;
  b[2].sites[2].request--;
  assert.match(incompatibility(a, b), /IEEE13.*2 s.*订单/);
});

test("同订单对照拒绝单侧或双侧缺测及不同种子", () => {
  const a = frames(),
    b = frames();
  b.meta.seed++;
  assert.match(incompatibility(a, b), /种子/);
  delete a.meta.seed;
  delete b.meta.seed;
  assert.match(incompatibility(a, b), /种子/);
  a.meta.seed = b.meta.seed = 42;
  b[0].sites[0].request = null;
  assert.match(incompatibility(a, b), /订单/);
  a[0].sites[0].request = null;
  assert.match(incompatibility(a, b), /订单/);
});

test("旧版分层互换仍允许上层产生不同的订单", () => {
  const a = frames("r510"),
    b = frames("r510");
  b[0].sites[0].request++;
  assert.equal(incompatibility(a, b), "");
});
