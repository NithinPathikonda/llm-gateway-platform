/* Progressive enhancement for /agent: example prompt buttons, character counter, and submit state. */
(function () {
  "use strict";

  var input = document.getElementById("message-input");
  var counter = document.getElementById("char-counter");
  var form = document.getElementById("agent-chat-form");
  var sendBtn = document.getElementById("send-btn");
  var maxChars = input ? parseInt(input.getAttribute("maxlength") || "1000", 10) : 1000;

  function updateCounter() {
    if (!input || !counter) {
      return;
    }
    var length = input.value.length;
    counter.textContent = String(length) + " / " + String(maxChars);
  }

  if (input) {
    input.addEventListener("input", updateCounter);
    updateCounter();
  }

  var buttons = document.querySelectorAll(".example-btn");
  for (var i = 0; i < buttons.length; i += 1) {
    buttons[i].addEventListener("click", function (event) {
      var target = event.currentTarget;
      var promptText = target ? target.getAttribute("data-prompt") : "";
      if (input && promptText) {
        input.value = promptText;
        updateCounter();
        input.focus();
      }
    });
  }

  if (form && sendBtn) {
    form.addEventListener("submit", function () {
      sendBtn.disabled = true;
      sendBtn.textContent = "Running agent...";
    });
  }
})();
