/* Live laptop webcam mode with clean track lifecycle and frame skipping */
window.FaceWebcamMode = (function ($, app) {
  "use strict";

  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  function stopCamera() {
    const wc = app.state.webcam;
    wc.running = false;

    if (wc.timerId) {
      clearTimeout(wc.timerId);
      wc.timerId = null;
    }

    if (wc.stream) {
      wc.stream.getTracks().forEach(function (track) {
        track.stop();
      });
      wc.stream = null;
    }

    const videoEl = document.getElementById("webcam-preview");
    if (videoEl) {
      videoEl.srcObject = null;
    }

    $("#webcam-start-btn").prop("disabled", false);
    $("#webcam-stop-btn").prop("disabled", true);
  }

  function scheduleNextFrame() {
    const wc = app.state.webcam;
    if (!wc.running) {
      return;
    }
    wc.timerId = setTimeout(sendNextFrame, 120);
  }

  function sendNextFrame() {
    const wc = app.state.webcam;
    if (!wc.running || app.state.mode !== "webcam") {
      return;
    }
    if (app.state.inFlight) {
      scheduleNextFrame();
      return;
    }

    const videoEl = document.getElementById("webcam-preview");
    if (!videoEl || !videoEl.videoWidth || !videoEl.videoHeight) {
      scheduleNextFrame();
      return;
    }

    captureCanvas.width = videoEl.videoWidth;
    captureCanvas.height = videoEl.videoHeight;
    captureCtx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);

    captureCanvas.toBlob(function (blob) {
      if (!blob || !wc.running) {
        scheduleNextFrame();
        return;
      }

      const interval = app.state.inferenceInterval || 3;
      const currentIdx = wc.frameIndex;
      wc.frameIndex += 1;

      const formData = new FormData();
      formData.append("file", blob, "frame.jpg");
      formData.append("frame_index", String(currentIdx));
      formData.append("session_id", wc.sessionId);
      formData.append("inference_interval", String(interval));

      app.state.inFlight = true;
      app.api.recognizeWebcamFrame(formData)
        .done(function (res) {
          if (!wc.running || app.state.mode !== "webcam") {
            return;
          }
          app.renderOverlays(videoEl, res.faces || [], res.width, res.height);
          app.renderFaceList(res.faces || [], Boolean(res.inferred));
          app.setStatus("ready", "Webcam active");
        })
        .fail(function (xhr) {
          if (!wc.running) {
            return;
          }
          app.clearResults();
          app.setStatus("error", app.parseApiError(xhr));
        })
        .always(function () {
          app.state.inFlight = false;
          scheduleNextFrame();
        });
    }, "image/jpeg", 0.85);
  }

  function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      app.setStatus("error", "Browser camera API is unavailable in this context.");
      return;
    }

    const wc = app.state.webcam;
    if (wc.running) {
      return;
    }

    app.clearResults();
    app.setStatus("loading", "Requesting camera permission...");
    $("#webcam-start-btn").prop("disabled", true);

    navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      .then(function (stream) {
        if (app.state.mode !== "webcam") {
          stream.getTracks().forEach(function (t) { t.stop(); });
          return;
        }
        wc.stream = stream;
        wc.running = true;
        wc.frameIndex = 0;

        const videoEl = document.getElementById("webcam-preview");
        videoEl.srcObject = stream;
        app.showStageMedia("webcam-preview");
        $("#webcam-stop-btn").prop("disabled", false);
        app.setStatus("ready", "Webcam active");
        scheduleNextFrame();
      })
      .catch(function (err) {
        $("#webcam-start-btn").prop("disabled", false);
        const denied = err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError");
        app.setStatus(
          "error",
          denied
            ? "Camera permission denied. Allow camera access in browser settings or use Image/Video mode."
            : "Unable to access camera."
        );
      });
  }

  $(function () {
    $("#webcam-start-btn").on("click", startCamera);
    $("#webcam-stop-btn").on("click", function () {
      stopCamera();
      app.clearResults();
      app.showStageMedia(null, "Start the camera to run live webcam recognition.");
      app.setStatus("idle", "Camera stopped");
    });

    $(window).on("beforeunload", stopCamera);
  });

  return {
    stop: stopCamera
  };
})(jQuery, window.FaceApp);
