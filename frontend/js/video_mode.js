/* Video recognition mode with frame-skipping timeline playback */
(function ($, app) {
  "use strict";

  let selectedVideo = null;
  let objectUrl = null;

  function syncVideoOverlay(videoEl) {
    const timeline = app.state.videoTimeline;
    if (!timeline || !timeline.length || !videoEl.videoWidth) {
      return;
    }

    const idx = Math.min(
      timeline.length - 1,
      Math.max(0, Math.round(videoEl.currentTime * app.state.videoFps))
    );
    const entry = timeline[idx];
    if (!entry) {
      return;
    }

    app.renderOverlays(videoEl, entry.faces || [], videoEl.videoWidth, videoEl.videoHeight);
    app.renderFaceList(entry.faces || [], Boolean(entry.inferred));
  }

  $(function () {
    const $input = $("#video-file-input");
    const $submit = $("#video-submit-btn");
    const videoEl = document.getElementById("video-preview");

    function clearSelectedVideo() {
      selectedVideo = null;
      $input.val("");
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }
      if (!videoEl.paused) {
        videoEl.pause();
      }
      videoEl.removeAttribute("src");
      videoEl.load();
      $("#video-file-name").text("No file selected");
      $("#video-clear-file").addClass("is-hidden");
      $submit.prop("disabled", true);
      app.state.videoTimeline = [];
      app.clearResults(false);
      app.showStageMedia(null);
      app.setStatus("idle", "");
    }

    $("#video-clear-file").on("click", clearSelectedVideo);

    $input.on("change", function () {
      const file = this.files && this.files[0] ? this.files[0] : null;
      app.clearResults(false);
      app.state.videoTimeline = [];

      if (objectUrl) {
        URL.revokeObjectURL(objectUrl);
        objectUrl = null;
      }

      selectedVideo = file;
      if (!file) {
        clearSelectedVideo();
        return;
      }

      $("#video-file-name").text(file.name);
      $("#video-clear-file").removeClass("is-hidden");
      objectUrl = URL.createObjectURL(file);
      videoEl.src = objectUrl;
      app.showStageMedia("video-preview");
      $submit.prop("disabled", false);
      app.setStatus("idle", "");
    });

    videoEl.addEventListener("timeupdate", function () {
      if (app.state.mode === "video" && app.state.videoTimeline.length) {
        syncVideoOverlay(videoEl);
      }
    });

    $submit.on("click", function () {
      if (!selectedVideo || app.state.inFlight) {
        return;
      }

      const interval = app.state.inferenceInterval || 3;
      app.state.inFlight = true;
      $submit.prop("disabled", true);
      app.clearResults();
      app.state.videoTimeline = [];
      app.setStatus("loading", "Processing video (interval every " + interval + " frames)...");

      const formData = new FormData();
      formData.append("file", selectedVideo);

      app.api.recognizeVideo(formData, interval)
        .done(function (res) {
          app.state.videoTimeline = res.timeline || [];
          app.state.videoFps = res.fps_source || 25;

          if (app.state.videoTimeline.length) {
            const first = app.state.videoTimeline[0];
            app.renderOverlays(videoEl, first.faces || [], res.width, res.height);
            app.renderFaceList(first.faces || []);
          }

          app.setStatus(
            "ready",
            "Video processed. Play video to inspect frame overlays."
          );
        })
        .fail(function (xhr) {
          app.clearResults();
          app.setStatus("error", app.parseApiError(xhr));
        })
        .always(function () {
          app.state.inFlight = false;
          $submit.prop("disabled", !selectedVideo);
        });
    });
  });
})(jQuery, window.FaceApp);
