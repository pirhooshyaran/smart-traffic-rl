"use strict";
// The eight routes mirror environment.network.ROUTES. Coordinates increase south and east.
const routes = [
  [0, 2],
  [1, 3],
  [2, 0],
  [3, 1],
  [1, 0],
  [3, 2],
  [0, 1],
  [2, 3],
];
const nodes = [
  [280, 208],
  [920, 208],
  [280, 522],
  [920, 522],
];
const directions = [
  [0, 1],
  [0, -1],
  [-1, 0],
  [1, 0],
];
const palette = ["#ffbf49", "#80ccff", "#fffdf3", "#ff8c63", "#beacf3", "#53d8c9", "#f7f7ed"];
function rect(c, x, y, w, h, color, r = 0) {
  c.fillStyle = color;
  c.beginPath();
  c.roundRect(x, y, w, h, r);
  c.fill();
}
function circle(c, x, y, r, color) {
  c.fillStyle = color;
  c.beginPath();
  c.arc(x, y, r, 0, Math.PI * 2);
  c.fill();
}
function line(c, x, y, X, Y, color, w = 2) {
  c.strokeStyle = color;
  c.lineWidth = w;
  c.beginPath();
  c.moveTo(x, y);
  c.lineTo(X, Y);
  c.stroke();
}
function landscape() {
  const canvas = document.createElement("canvas");
  canvas.width = 1200;
  canvas.height = 730;
  const c = canvas.getContext("2d");
  rect(c, 0, 0, 1200, 730, "#cde0c5");
  function tree(x, y) {
    circle(c, x + 3, y + 4, 11, "#adc3a9");
    circle(c, x, y, 11, "#699b7b");
    circle(c, x - 2, y - 2, 8, "#92bc91");
  }
  for (const [x, w] of [
    [0, 223],
    [337, 526],
    [977, 223],
  ])
    for (const [y, h] of [
      [0, 151],
      [265, 200],
      [579, 151],
    ]) {
      for (let i = x + 17; i < x + w - 5; i += 36) {
        tree(i, y + 14);
        tree(i, y + h - 14);
      }
      if (x === 337 && y === 265) {
        rect(c, 494, 294, 212, 142, "#82b789", 8);
        c.strokeStyle = "#fffce0";
        c.lineWidth = 2;
        c.strokeRect(504, 304, 192, 122);
        c.strokeRect(504, 343, 25, 44);
        c.strokeRect(671, 343, 25, 44);
        line(c, 600, 304, 600, 426, "#fffce0");
        c.beginPath();
        c.arc(600, 365, 23, 0, 7);
        c.stroke();
        for (const X of [362, 411, 455, 745, 789, 838]) for (const Y of [315, 360, 405]) tree(X, Y);
      } else {
        for (let X = x + 12; X < x + w - 72; X += 106) {
          rect(c, X + 4, y + 44, 84, h - 77, "#adbbb3", 5);
          rect(c, X, y + 38, 84, h - 77, "#f3efe4", 4);
          rect(c, X + 5, y + 43, 74, h - 87, "#d7d8d0", 3);
          rect(c, X + 12, y + 50, 14, 11, "#acbfbe");
          rect(c, X + 31, y + 50, 14, 11, "#acbfbe");
        }
      }
    }
  for (const [w, col] of [
    [112, "#f5f2e9"],
    [94, "#71808a"],
    [88, "#414e5a"],
  ]) {
    for (const x of [280, 920]) line(c, x, 0, x, 730, col, w);
    for (const y of [208, 522]) line(c, 0, y, 1200, y, col, w);
  }
  c.setLineDash([16, 10]);
  for (const x of [280, 920])
    for (const [u, v] of [
      [0, 160],
      [256, 474],
      [570, 730],
    ])
      line(c, x, u, x, v, "#ffda94");
  for (const y of [208, 522])
    for (const [u, v] of [
      [0, 232],
      [328, 872],
      [968, 1200],
    ])
      line(c, u, y, v, y, "#ffda94");
  c.setLineDash([]);
  nodes.forEach(([x, y], i) => {
    rect(c, x - 38, y - 38, 76, 76, "#354452", 6);
    c.fillStyle = "white";
    c.font = "bold 22px Arial";
    c.textAlign = "center";
    c.fillText("I" + (i + 1), x, y + 8);
    for (const [dx, dy] of directions) {
      c.save();
      c.translate(x, y);
      c.rotate(Math.atan2(dy, dx));
      line(c, -48, 3, -48, 42, "white", 4);
      for (const t of [-123, 117]) {
        line(c, t - 12, 22, t + 12, 22, "#e9eef2", 3);
        for (const s of [-1, 1]) line(c, t + 12, 22, t + 3, 22 + s * 7, "#e9eef2", 3);
      }
      c.restore();
    }
  });
  return canvas;
}
const ground = landscape();
function position(route, cell, n) {
  const [dx, dy] = directions[route >> 1],
    [x, y] = nodes[routes[route][0]];
  const outer = dx ? 280 : 208,
    span = dx ? 640 : 314,
    seg = Math.min(2, Math.floor(cell / n));
  const start = [-outer, 49, span + 49][seg],
    end = [-49, span - 49, span + outer][seg];
  const d = start + ((end - start) * (cell - seg * n + 0.5)) / n;
  return [
    x + dx * d - dy * 22,
    y + dy * d + dx * 22,
    Math.atan2(dy, dx),
    Math.min(32, ((end - start) / n) * 0.91),
  ];
}
function drawMap(canvas, f, next, t) {
  const c = canvas.getContext("2d");
  c.drawImage(ground, 0, 0);
  nodes.forEach(([x, y], i) =>
    directions.forEach(([dx, dy], j) => {
      const q = f.queues[i][j],
        outer = dx ? 280 : 208;
      const length = routes.slice(2 * j, 2 * j + 2).some((r) => r[0] === i)
        ? outer
        : (dx ? 640 : 314) - 49;
      c.save();
      c.translate(x, y);
      c.rotate(Math.atan2(dy, dx));
      line(c, -length, 43, -51, 43, q < 3 ? "#45d29a" : q < 6 ? "#ffb63c" : "#ff5f59", 6);
      c.restore();
      const X = x - dx * 63 - dy * 61,
        Y = y - dy * 63 + dx * 61;
      const state = (t > 0 ? next : f).signals[i],
        axis = dy ? "NS" : "EW";
      const on = state === "GREEN_" + axis ? 2 : state === "YELLOW_" + axis ? 1 : 0;
      rect(c, X - 13, Y - 30, 26, 60, "#102536", 6);
      ["#ff5255", "#ffbc32", "#26ed9c"].forEach((color, k) =>
        circle(c, X, Y - 19 + k * 19, 7, k === on ? color : "#445565"),
      );
    }),
  );
  const dest = new Map(next.cars.map(([id, r, p]) => [id, p]));
  for (const [id, r, p] of f.cars) {
    const a = position(r, p, f.length),
      b = position(r, dest.get(id) ?? p + 1, f.length);
    const len = a[3] + (b[3] - a[3]) * t,
      w = Math.min(17, len * 0.68),
      color = palette[id % palette.length];
    c.save();
    c.translate(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
    c.rotate(a[2]);
    rect(c, -len / 2 - 1, -w / 2 - 1, len + 2, w + 2, "#132a3b", w * 0.26);
    rect(c, -len / 2, -w / 2, len, w, color, w * 0.24);
    rect(c, -len * 0.31, -w * 0.4, len * 0.62, w * 0.8, "#20364c", 2);
    rect(c, -len * 0.19, -w * 0.39, len * 0.34, w * 0.78, color, 1);
    for (const s of [-1, 1]) {
      circle(c, len * 0.43, s * w * 0.29, 1.5, "#fffce5");
      circle(c, -len * 0.43, s * w * 0.29, 1.5, "#ff4545");
    }
    c.restore();
  }
}
