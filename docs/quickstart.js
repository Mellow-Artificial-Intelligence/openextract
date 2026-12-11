"use strict";

const languages = document.querySelector(".languages");
const options = languages.querySelectorAll("button");

function showExample(selected) {
  for (const option of options) {
    const panel = document.getElementById(option.getAttribute("aria-controls"));
    panel.hidden = option !== selected;
    option.setAttribute("aria-pressed", String(option === selected));
  }
}

// Without JavaScript both examples stay readable in the document.
for (const option of options) {
  option.addEventListener("click", () => showExample(option));
}
showExample(options[0]);
languages.hidden = false;

for (const button of document.querySelectorAll("[data-copy]")) {
  const source = document.getElementById(button.dataset.copy);
  const status = document.createElement("span");
  status.setAttribute("role", "status");
  button.append(status);
  button.hidden = false;
  let reset;

  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(source.textContent);
      status.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      status.textContent = "Selected for copying";
    }
    clearTimeout(reset);
    reset = setTimeout(() => { status.textContent = ""; }, 1800);
  });
}
