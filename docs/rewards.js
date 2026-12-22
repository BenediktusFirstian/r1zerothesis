// The three reward totals (thesis eq 2.4, 2.5, 2.8) for a well-formatted answer with no repetition.
// Mirrors minithesis/rewards.py; eq 2.6 uses the corrected form.
const MAX_LEN = 500;
const cosine = (ok, len) => {
  const c = Math.cos(Math.PI * Math.min(len / MAX_LEN, 1));
  return ok ? 0.8 + 0.1 * (1 + c) : -0.1 - 0.4 * (1 + c);
};
const totals = (ok, len, steps) => {
  const acc = ok ? 1 : 0, cos = cosine(ok, len), reasoning = Math.min(1, steps / 3);
  return {
    default: 0.8 * acc + 0.2,
    cosine: 0.8 * acc + 0.05 + 0.1 * cos + 0.05,
    complete: 0.7 * acc + 0.05 + 0.1 * cos + 0.05 + 0.1 * reasoning,
  };
};

const $ = (id) => document.getElementById(id);
function update() {
  const ok = document.querySelector('input[name="ok"]:checked').value === "1";
  const len = +$("len").value, steps = +$("step").value;
  $("lenOut").textContent = len;
  $("stepOut").textContent = steps === 3 ? "3 or more" : steps;
  for (const [name, value] of Object.entries(totals(ok, len, steps))) $("s-" + name).textContent = value.toFixed(3);
  $("say").textContent = ok
    ? "For a correct answer, all three pay well. Cosine-Penalty and Complete pay slightly less as it gets longer."
    : "Default pays every well-formatted wrong answer the same. The other two pay more for a longer wrong answer.";
}
$("lab").addEventListener("input", update);
update();
