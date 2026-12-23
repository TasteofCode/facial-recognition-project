/* Enrollment (file upload + live webcam capture) and Gallery management module */
window.FaceGalleryMode = (function ($, app) {
  "use strict";

  let enrolStream = null;
  let capturedBlobs = [];
  const capCanvas = document.createElement("canvas");
  const capCtx = capCanvas.getContext("2d");

  function stopEnrolCamera() {
    if (enrolStream) {
      enrolStream.getTracks().forEach(function (t) { t.stop(); });
      enrolStream = null;
    }
    const videoEl = document.getElementById("webcam-preview");
    if (videoEl && app.state.mode === "enrol") {
      videoEl.srcObject = null;
      app.showStageMedia(null);
    }
    $("#enrol-cam-toggle").text("Use Webcam");
    $("#enrol-cam-capture").prop("disabled", true);
  }

  function updateCaptureUI() {
    const fileCount = $("#enrol-files-input")[0].files ? $("#enrol-files-input")[0].files.length : 0;
    const total = fileCount + capturedBlobs.length;
    $("#enrol-cam-capture").text("Capture (" + capturedBlobs.length + ")");
    if (capturedBlobs.length && fileCount) {
      $("#enrol-files-name").text(fileCount + " file(s) + " + capturedBlobs.length + " snap(s)");
    } else if (capturedBlobs.length) {
      $("#enrol-files-name").text(capturedBlobs.length + " webcam snap(s) ready");
    } else if (fileCount) {
      $("#enrol-files-name").text(fileCount + " file(s) selected");
    } else {
      $("#enrol-files-name").text("No files selected");
    }
    $("#enrol-clear-files").toggleClass("is-hidden", total === 0);
  }

  function renderGallery(identities) {
    const $list = $("#gallery-list");
    $list.empty();

    if (!identities || !identities.length) {
      $list.html('<li class="empty-row">No enrolled identities yet.</li>');
      return;
    }

    identities.forEach(function (item) {
      const $li = $('<li class="item-row"></li>');
      const $main = $('<div class="item-main"></div>');
      $main.append($('<span class="item-name"></span>').text(item.identity));
      $main.append(
        $('<span class="item-meta"></span>').text(item.sample_count + " sample(s)")
      );

      const $del = $('<button type="button" class="link-btn">Remove</button>');
      $del.on("click", function () {
        if (app.state.inFlight) {
          return;
        }
        app.state.inFlight = true;
        app.api.deleteIdentity(item.identity)
          .done(function (res) {
            app.setStatus("ready", res.message || "Identity removed.");
            loadGallery();
            app.refreshHealth();
          })
          .fail(function (xhr) {
            app.setStatus("error", app.parseApiError(xhr));
          })
          .always(function () {
            app.state.inFlight = false;
          });
      });

      $li.append($main).append($del);
      $list.append($li);
    });
  }

  function loadGallery() {
    app.api.getGallery()
      .done(function (res) {
        renderGallery(res.identities || []);
      })
      .fail(function () {
        $("#gallery-list").html('<li class="empty-row">Unable to load gallery.</li>');
      });
  }

  $(function () {
    const $filesInput = $("#enrol-files-input");

    $filesInput.on("change", updateCaptureUI);

    $("#enrol-clear-files").on("click", function () {
      $filesInput.val("");
      capturedBlobs = [];
      updateCaptureUI();
    });

    $("#enrol-cam-toggle").on("click", function () {
      if (enrolStream) {
        stopEnrolCamera();
        app.setStatus("idle", "");
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        app.setStatus("error", "Browser camera API is unavailable in this context.");
        return;
      }
      app.setStatus("loading", "Starting webcam for enrollment...");
      navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        .then(function (stream) {
          if (app.state.mode !== "enrol") {
            stream.getTracks().forEach(function (t) { t.stop(); });
            return;
          }
          enrolStream = stream;
          const videoEl = document.getElementById("webcam-preview");
          videoEl.srcObject = stream;
          app.showStageMedia("webcam-preview");
          $("#enrol-cam-toggle").text("Stop Cam");
          $("#enrol-cam-capture").prop("disabled", false);
          app.setStatus("ready", "Camera ready. Click Capture 3–5 times.");
        })
        .catch(function () {
          app.setStatus("error", "Camera permission denied or unavailable.");
        });
    });

    $("#enrol-cam-capture").on("click", function () {
      const videoEl = document.getElementById("webcam-preview");
      if (!enrolStream || !videoEl || !videoEl.videoWidth) {
        return;
      }
      capCanvas.width = videoEl.videoWidth;
      capCanvas.height = videoEl.videoHeight;
      capCtx.drawImage(videoEl, 0, 0, capCanvas.width, capCanvas.height);
      capCanvas.toBlob(function (blob) {
        if (!blob) {
          return;
        }
        capturedBlobs.push(blob);
        updateCaptureUI();
        app.setStatus("ready", "Captured sample " + capturedBlobs.length + ".");
      }, "image/jpeg", 0.92);
    });

    $("#gallery-refresh-btn").on("click", loadGallery);

    $("#enrol-form").on("submit", function (e) {
      e.preventDefault();
      if (app.state.inFlight) {
        return;
      }

      const name = String($("#enrol-name-input").val() || "").trim();
      const files = $filesInput[0].files;
      const hasFiles = files && files.length > 0;

      if (!name) {
        app.setStatus("error", "Enter an identity name.");
        return;
      }
      if (!hasFiles && !capturedBlobs.length) {
        app.setStatus("error", "Select file(s) or capture webcam samples.");
        return;
      }

      const formData = new FormData();
      formData.append("identity", name);
      if (hasFiles) {
        for (let i = 0; i < files.length; i++) {
          formData.append("files", files[i]);
        }
      }
      capturedBlobs.forEach(function (blob, idx) {
        formData.append("files", blob, "webcam_sample_" + idx + ".jpg");
      });

      app.state.inFlight = true;
      $("#enrol-submit-btn").prop("disabled", true);
      app.setStatus("loading", "Enrolling " + name + "...");

      app.api.enrol(formData)
        .done(function (res) {
          const msg = (res.total_samples && res.total_samples < 3)
            ? (res.message + " Add 3–5 varied samples for best stability.")
            : (res.message || "Enrollment complete.");
          app.setStatus("ready", msg);
          $("#enrol-name-input").val("");
          $filesInput.val("");
          capturedBlobs = [];
          stopEnrolCamera();
          updateCaptureUI();
          loadGallery();
          app.refreshHealth();
        })
        .fail(function (xhr) {
          app.setStatus("error", app.parseApiError(xhr));
        })
        .always(function () {
          app.state.inFlight = false;
          $("#enrol-submit-btn").prop("disabled", false);
        });
    });

    $(window).on("beforeunload", stopEnrolCamera);
    loadGallery();
  });

  return {
    stopCamera: stopEnrolCamera
  };
})(jQuery, window.FaceApp);
