/* Lightweight progressive-enhancement interactions for the Chronicle */
(function () {
  // 1. Theme toggle (persisted in localStorage)
  var toggle = document.getElementById("theme-toggle");
  function syncIcon() {
    if (!toggle) return;
    var theme = document.documentElement.getAttribute("data-theme") || "dark";
    var icon = toggle.querySelector(".theme-icon");
    if (icon) icon.textContent = theme === "dark" ? "☀" : "☾";
  }
  syncIcon();
  if (toggle) {
    toggle.addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme") || "dark";
      var next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try {
        localStorage.setItem("chronicle-theme", next);
      } catch (e) {}
      syncIcon();
    });
  }

  // 2. Timeline chronological <-> newest-first sort toggle
  var list = document.getElementById("timeline-list");
  var sortBtns = document.querySelectorAll(".sort-btn");
  if (list && sortBtns.length) {
    sortBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var dir = btn.getAttribute("data-sort");
        sortBtns.forEach(function (b) {
          b.classList.toggle("active", b === btn);
        });
        var items = Array.prototype.slice.call(list.children);
        items.sort(function (a, b) {
          var pa = parseInt(a.getAttribute("data-phase") || "0", 10);
          var pb = parseInt(b.getAttribute("data-phase") || "0", 10);
          return dir === "desc" ? pb - pa : pa - pb;
        });
        items.forEach(function (el) {
          list.appendChild(el);
        });
      });
    });
  }

  // 3. Click-to-zoom lightbox for story figures
  var lb = document.getElementById("lightbox");
  var lbImg = document.getElementById("lightbox-img");
  var lbCap = document.getElementById("lightbox-caption");
  var lbClose = document.getElementById("lightbox-close");
  if (lb && lbImg && lbCap) {
    document.querySelectorAll(".lightbox-trigger").forEach(function (link) {
      link.addEventListener("click", function (ev) {
        ev.preventDefault();
        lbImg.src = link.getAttribute("href") || "";
        var img = link.querySelector("img");
        lbImg.alt = img ? img.alt : "";
        lbCap.textContent = link.getAttribute("data-caption") || "";
        lb.hidden = false;
      });
    });
    function closeLightbox() {
      lb.hidden = true;
      lbImg.src = "";
    }
    if (lbClose) lbClose.addEventListener("click", closeLightbox);
    lb.addEventListener("click", function (ev) {
      if (ev.target === lb) closeLightbox();
    });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !lb.hidden) closeLightbox();
    });
  }
})();
