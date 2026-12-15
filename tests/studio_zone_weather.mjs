import { test } from "node:test";
import assert from "node:assert/strict";
import { parseWeather, weatherAt } from "../studio/web/zone-weather.js";

function sample() {
  return {
    schema: "powerzoo.zone-weather.v1",
    source: "observed",
    start: "2026-12-15T12:00:00+08:00",
    stations: {
      IEEE34: {
        pv_capacity_kw: 12,
        wind_capacity_kw: 0,
        samples: [
          {
            t_s: 2,
            wind_deg: 350,
            pv_kw: 2,
            temp_c: -5,
            forecast: { wind_deg: 5 },
          },
          {
            t_s: 6,
            wind_deg: 10,
            pv_kw: 10,
            temp_c: null,
            forecast: { wind_deg: 355 },
          },
          { t_s: 8, wind_deg: 360, pv_kw: 0 },
        ],
      },
    },
  };
}
test("实测和预测各自走风向短弧，缺测不补零", () => {
  const data = parseWeather(sample());
  const mid = weatherAt(data, "IEEE34", 4);
  assert.equal(mid.pv_kw, 6);
  assert.equal(mid.wind_deg, 0);
  assert.equal(mid.forecast.wind_deg, 0);
  assert.equal(mid.temp_c, null);
  assert.equal(mid.wind_kw, null);
  assert.equal(weatherAt(data, "IEEE34", 7).forecast, null);
});
test("支持端点、单站和单点，不向外延伸", () => {
  const data = parseWeather(sample());
  assert.equal(weatherAt(data, "IEEE34", 2).temp_c, -5);
  assert.equal(weatherAt(data, "IEEE34", 8).wind_deg, 0);
  assert.equal(weatherAt(data, "IEEE34", 8).pv_kw, 0);
  for (const t of [1, 9, NaN, null])
    assert.equal(weatherAt(data, "IEEE34", t), null);
  assert.equal(weatherAt(data, "IEEE13", 2), null);
  const single = sample();
  single.stations.IEEE34.samples.length = 1;
  assert.equal(weatherAt(parseWeather(single), "IEEE34", 2).pv_kw, 2);
});
test("拒绝不合法的版本、日期、容量与记录", () => {
  for (const patch of [
    { schema: "other" },
    { source: "other" },
    { seed: 1.2 },
    { start: "2026-12-15T12:00:00" },
    { start: "2026-02-30T12:00:00Z" },
    { stations: {} },
    { stations: { test: {} } },
  ])
    assert.throws(() => parseWeather({ ...sample(), ...patch }));
  for (const patch of [
    { t_s: 2 },
    { t_s: -1 },
    { pv_kw: 13 },
    { wind_kw: -1 },
    { wind_kw: 1 },
    { forecast: { pv_kw: -1 } },
    { cloud_pct: 101 },
    { wind_deg: 361 },
    { gust_mps: 1, wind_mps: 3 },
    { temp_c: "20" },
    { poa_wm2: Infinity },
  ]) {
    const raw = sample();
    Object.assign(raw.stations.IEEE34.samples[1], patch);
    assert.throws(() => parseWeather(raw));
  }
});
