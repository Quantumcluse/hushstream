"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const sides = {};
let setup = { topics: [], sensitive: [], examples: [] };
let truth = null;

function makeSide(name) {
  const root = $(`#${name}`);
  root.append($("#side").content.cloneNode(true));
  const rows = {};
  for (const topic of setup.topics) {
    const row = document.createElement("li");
    const label = document.createElement("span");
    const track = document.createElement("span");
    const bar = document.createElement("span");
    const value = document.createElement("span");
    label.textContent = topic;
    track.className = "track";
    bar.className = "bar";
    value.textContent = "–";
    track.append(bar);
    row.append(label, track, value);
    $(".guess", root).append(row);
    rows[topic] = { row, bar, value };
  }
  return { root, rows, records: [] };
}

function reset(side) {
  side.records = [];
  $(".answer", side.root).textContent = "";
  $(".wire", side.root).textContent = "";
  $(".verdict", side.root).textContent = "";
  for (const [topic, { row, bar, value }] of Object.entries(side.rows)) {
    row.classList.toggle("truth", topic === truth);
    bar.style.width = "0";
    value.textContent = "–";
  }
  draw(side);
}

function draw(side) {
  const canvas = $("canvas", side.root);
  const context = canvas.getContext("2d");
  const { width, height } = canvas;
  context.clearRect(0, 0, width, height);
  // The first record holds the HTTP headers and is the same for every answer.
  const records = side.records.slice(1);
  if (!records.length) return;
  const end = Math.max(8, records[records.length - 1].t);
  const top = Math.max(60, ...records.map((r) => r.size));
  context.fillStyle = getComputedStyle($("h2", side.root)).color;
  for (const r of records) {
    const h = (r.size / top) * (height - 8);
    context.fillRect((r.t / end) * (width - 3), height - h, 2.5, h);
  }
  const distinct = new Set(records.map((r) => r.size)).size;
  $(".wire", side.root).textContent =
    `${records.length} records, ${distinct === 1 ? "all the same size" : `${distinct} different sizes`}, ${records[records.length - 1].t.toFixed(1)} s`;
}

function showGuess(side, event) {
  // The last record only ends the HTTP body and is the same for every answer.
  side.records.pop();
  draw(side);
  let best = null;
  for (const [topic, score] of Object.entries(event.scores)) {
    side.rows[topic].bar.style.width = `${score * 100}%`;
    side.rows[topic].value.textContent = `${Math.round(score * 100)}%`;
    if (best === null || score > event.scores[best]) best = topic;
  }
  const sure = `Best guess: ${best}, ${Math.round(event.scores[best] * 100)}% confident.`;
  const check = truth ? (best === truth ? " Correct." : ` Wrong, it was ${truth}.`) : "";
  $(".verdict", side.root).textContent = sure + check;
}

async function ask(prompt) {
  const example = setup.examples.find((e) => e.prompt === prompt);
  truth = example ? example.topic : null;
  Object.values(sides).forEach(reset);
  const response = await fetch("api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  if (!response.ok) throw new Error(`The demo server answered ${response.status}.`);
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      const side = sides[event.side];
      if (event.type === "text") $(".answer", side.root).append(event.text);
      else if (event.type === "request") side.records = [];
      else if (event.type === "record") { side.records.push(event); draw(side); }
      else if (event.type === "guess") showGuess(side, event);
      else if (event.type === "error") $(".verdict", side.root).textContent = `Failed: ${event.text}`;
    }
  }
}

$("#ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("#send").disabled = true;
  $("#status").textContent = "Answering over both connections…";
  try {
    await ask($("#prompt").value.trim());
    $("#status").textContent = "Done.";
  } catch (error) {
    $("#status").textContent = error.message;
  }
  $("#send").disabled = false;
});

(async () => {
  setup = await (await fetch("api/examples")).json();
  for (const name of ["plain", "hush"]) sides[name] = makeSide(name);
  const select = $("#example");
  for (const topic of setup.topics) {
    const group = document.createElement("optgroup");
    group.label = setup.sensitive.includes(topic) ? `${topic} (sensitive)` : topic;
    for (const example of setup.examples.filter((e) => e.topic === topic)) {
      group.append(new Option(example.prompt));
    }
    select.append(group);
  }
  const copy = () => { $("#prompt").value = select.value; };
  select.addEventListener("change", copy);
  copy();
})();
