// Show/hide password toggles and double-submit protection. No data leaves the page.
document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll("[data-toggle]").forEach(function (button) {
    button.addEventListener("click", function () {
      var input = document.getElementById(button.dataset.toggle);
      if (!input) { return; }
      var hidden = input.type === "password";
      input.type = hidden ? "text" : "password";
      button.textContent = hidden ? "Hide" : "Show";
    });
  });
  document.querySelectorAll("form[method='post']").forEach(function (form) {
    form.addEventListener("submit", function () {
      var submit = form.querySelector("[type='submit']");
      if (submit) { setTimeout(function () { submit.disabled = true; }, 0); }
    });
  });
});
