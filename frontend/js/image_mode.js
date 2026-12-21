/* Image recognition mode */
(function ($, app) {
  "use strict";

  let selectedFile = null;
  let objectUrl = null;

  $(function () {
    const $input = $("#image-file-input");
    const $submit = $("#image-submit-btn");
    const imgEl = document.getElementById("image-preview");

    function clearSelectedImage() {
      selectedFile = null;
      $input.val("");
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
      imgEl.removeAttribute("src");
      $("#image-file-name").text("No file selected");
      $("#image-clear-file").addClass("is-hidden");
      $submit.prop("disabled", true);
      app.clearResults(false);
      app.showStageMedia(null);
      app.setStatus("idle", "");
    }

    $("#image-clear-file").on("click", clearSelectedImage);

    $input.on("change", function () {
      const file = this.files && this.files[0] ? this.files[0] : null;
      app.clearResults(false);

      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }

      selectedFile = file;
      if (!file) {
        clearSelectedImage();
        return;
      }

      $("#image-file-name").text(file.name);
      $("#image-clear-file").removeClass("is-hidden");
      objectUrl = URL.createObjectURL(file);
      imgEl.onload = function () {
        app.showStageMedia("image-preview");
      };
      imgEl.src = objectUrl;
      $submit.prop("disabled", false);
      app.setStatus("idle", "");
    });

    $submit.on("click", function () {
      if (!selectedFile || app.state.inFlight) {
        return;
      }

      app.state.inFlight = true;
      $submit.prop("disabled", true);
      app.clearResults();
      app.setStatus("loading", "Running face detection and recognition...");

      const formData = new FormData();
      formData.append("file", selectedFile);

      app.api.recognizeImage(formData)
        .done(function (res) {
          app.renderFaceList(res.faces || []);
          app.renderOverlays(imgEl, res.faces || [], res.width, res.height);
          if (!res.face_count) {
            app.setStatus("empty", res.message || "No face detected.");
          } else {
            app.setStatus("ready", "Detected " + res.face_count + " face(s).");
          }
        })
        .fail(function (xhr) {
          app.clearResults();
          app.setStatus("error", app.parseApiError(xhr));
        })
        .always(function () {
          app.state.inFlight = false;
          $submit.prop("disabled", !selectedFile);
        });
    });
  });
})(jQuery, window.FaceApp);
