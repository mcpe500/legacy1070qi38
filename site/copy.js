/* Adds a Copy button to every code block. Without JavaScript the blocks stay plain and selectable. */
(function () {
  var blocks = document.querySelectorAll("pre");
  function fallback(text) {
    var t = document.createElement("textarea");
    t.value = text; t.setAttribute("readonly", ""); t.style.position = "fixed"; t.style.opacity = "0";
    document.body.appendChild(t); t.select();
    var ok = false; try { ok = document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(t); return ok;
  }
  blocks.forEach(function (pre) {
    var wrap = document.createElement("div"); wrap.className = "cmd";
    pre.parentNode.insertBefore(wrap, pre); wrap.appendChild(pre);
    var b = document.createElement("button");
    b.type = "button"; b.className = "copy"; b.textContent = "Copy";
    b.setAttribute("aria-label", "Copy this command block");
    b.addEventListener("click", function () {
      var text = pre.innerText.replace(/\n$/, "");
      var done = function (ok) {
        b.textContent = ok ? "Copied" : "Press Ctrl+C";
        setTimeout(function () { b.textContent = "Copy"; }, 1800);
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(fallback(text)); });
      else done(fallback(text));
    });
    wrap.appendChild(b);
  });
})();
