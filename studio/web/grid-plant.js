import { painter } from "./art.js";

export function plant(c, x, y, id, time, speed) {
  c.save();
  c.translate(x, y);
  const { box, oval, stroke, shadow } = painter(c);
  const color = ["", "#097e84", "#3062ab", "#bf6427"][id];
  shadow(0, 5, 64, 17);
  // 双曲线冷却塔，顶部椭圆与下缘共用光照方向。
  for (const [u, v] of [
    [-26, -14],
    [-48, 1],
  ]) {
    c.save();
    c.translate(u, v);
    const shade = c.createLinearGradient(-20, 0, 20, 0);
    shade.addColorStop(0, "#8aa7bb");
    shade.addColorStop(0.55, "#f5f5e8");
    shade.addColorStop(1, "#94adb8");
    c.fillStyle = shade;
    c.beginPath();
    c.moveTo(-19, 0);
    c.quadraticCurveTo(-8, -30, -15, -55);
    c.lineTo(15, -55);
    c.quadraticCurveTo(8, -30, 19, 0);
    c.quadraticCurveTo(0, 10, -19, 0);
    c.fill();
    oval(0, -55, 15, 5, "#e9f1ef");
    oval(0, -55, 12, 3.5, "#536d80");
    stroke(
      [
        [-13, -42],
        [0, -39],
        [13, -42],
      ],
      "#e67145",
      5,
    );
    c.restore();
  }
  box(17, 5, 0, 62, 44, 34, "#dbe7ea");
  box(17, 5, 34, 66, 48, 5, color);
  for (const a of [0, 12, 24, 36]) box(a, 28, 12, 7, 1, 13, "#478495");
  for (const a of [9, 23, 37]) box(a, 0, 39, 5, 20, 3, "#92bdcc");
  for (const a of [35, 48]) {
    box(a, -16, 0, 8, 8, 56, "#e7e6df");
    box(a, -16, 47, 9, 9, 5, "#e47450");
  }
  c.translate(-7, -6);
  oval(0, 0, 22, 22, color);
  oval(0, 0, 18, 18, "#f2fcff");
  oval(0, 0, 15, 15, "#1b4964");
  c.save();
  c.rotate((speed ?? 0) * time * 2.6);
  for (let j = 0; j < 6; j++) {
    c.rotate(Math.PI / 3);
    stroke(
      [
        [0, 0],
        [3, -12],
        [7, -8],
        [0, 0],
      ],
      null,
      0,
      [],
      "#9ed9e1",
    );
  }
  c.restore();
  oval(0, 0, 5, 5, "#ffba35");
  oval(33, -6, 6, 6, "#133956");
  oval(
    33,
    -6,
    4,
    4,
    speed == null ? "#afc3cd" : speed > 0 ? "#68f3b6" : "#ffa657",
  );
  c.restore();
}

export function transformer(c, x, y) {
  c.save();
  c.translate(x, y);
  const { box, shadow, oval } = painter(c);
  shadow(0, 4, 27, 9);
  box(0, 0, 0, 35, 24, 18, "#547a94");
  for (let i = -14; i <= 14; i += 4) box(i, 13, 1, 2, 5, 15, "#a7c0cb");
  box(0, 0, 18, 39, 27, 3, "#839ba9");
  for (const i of [-10, 0, 10]) {
    box(i, 0, 21, 4, 4, 10, "#994d29");
    for (let j = 0; j < 3; j++)
      oval(i * 0.81, -i * 0.34 - 20 - j * 3, 4, 1.5, "#d78a48");
  }
  c.restore();
}
