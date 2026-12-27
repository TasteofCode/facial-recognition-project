/* Centralised application state, API client, proportional overlay renderer, popup, and face queue. */
window.FaceApp = (function ($) {
  "use strict";

  const MAX_QUEUE_ITEMS = 8;
  let toastTimer = null;

  const state = {
    mode: "image",
    status: "idle", // idle | loading | ready | empty | error
    inFlight: false,
    showBoxes: true,
    inferenceInterval: 3,
    health: null,
    activeMediaEl: null,
    sourceWidth: 0,
    sourceHeight: 0,
    faces: [],
    faceQueue: [],
    webcam: {
      running: false,
      stream: null,
      frameIndex: 0,
      sessionId: "web-" + Math.random().toString(36).slice(2, 10),
      timerId: null
    },
    videoTimeline: [],
    videoFps: 25
  };

  function parseApiError(xhr) {
    if (xhr && xhr.responseJSON && xhr.responseJSON.detail) {
      return String(xhr.responseJSON.detail);
    }
    if (xhr && xhr.status === 0) {
      return "Recognition service is unreachable.";
    }
    if (xhr && xhr.status === 413) {
      return "Uploaded file is too large.";
    }
    return "Request failed. Please check your input and try again.";
  }

  const api = {
    health: function () {
      return $.ajax({ url: "/api/health", method: "GET" });
    },
    recognizeImage: function (formData) {
      return $.ajax({
        url: "/api/recognize/image",
        method: "POST",
        data: formData,
        processData: false,
        contentType: false
      });
    },
    recognizeVideo: function (formData, interval) {
      return $.ajax({
        url: "/api/recognize/video?inference_interval=" + encodeURIComponent(interval),
        method: "POST",
        data: formData,
        processData: false,
        contentType: false
      });
    },
    recognizeWebcamFrame: function (formData) {
      return $.ajax({
        url: "/api/recognize/webcam",
        method: "POST",
        data: formData,
        processData: false,
        contentType: false
      });
    },
    enrol: function (formData) {
      return $.ajax({
        url: "/api/enrol",
        method: "POST",
        data: formData,
        processData: false,
        contentType: false
      });
    },
    getGallery: function () {
      return $.ajax({ url: "/api/gallery", method: "GET" });
    },
    deleteIdentity: function (identity) {
      return $.ajax({
        url: "/api/gallery/" + encodeURIComponent(identity),
        method: "DELETE"
      });
    }
  };

  function hidePopup() {
    if (toastTimer) {
      clearTimeout(toastTimer);
      toastTimer = null;
    }
    $("#popup-toast").addClass("is-hidden").removeClass("is-ready is-error is-loading");
  }

  function showPopup(status, message) {
    if (!message || status === "idle") {
      hidePopup();
      return;
    }
    if (toastTimer) {
      clearTimeout(toastTimer);
      toastTimer = null;
    }

    const $toast = $("#popup-toast");
    $toast
      .removeClass("is-hidden is-ready is-error is-loading")
      .addClass("is-" + status);
    $("#popup-toast-text").text(message);

    if (status === "ready" || status === "empty") {
      toastTimer = setTimeout(hidePopup, 3500);
    }
  }

  function setStatus(status, message, perfText) {
    state.status = status;
    if (typeof perfText === "string") {
      $("#perf-readout").text(perfText);
    }
    if (status === "idle") {
      hidePopup();
    } else {
      showPopup(status, message);
    }
  }

  function renderQueue() {
    const $queue = $("#face-results-queue");
    $queue.empty();
    $("#face-count-badge").text(String(state.faceQueue.length));

    if (!state.faceQueue.length) {
      $queue.html('<span class="empty-row">No faces detected yet.</span>');
      return;
    }

    state.faceQueue.forEach(function (entry, idx) {
      const isMatched = Boolean(entry.matched);
      const tagClass = isMatched ? "is-matched" : "is-unknown";
      const tagText = isMatched ? "MATCH" : "UNKNOWN";

      const $card = $('<div class="queue-item"></div>');
      if (idx === 0) {
        $card.addClass("is-latest");
      }

      const distNum = Number(entry.distance);
      const distLabel = (Number.isFinite(distNum) && distNum >= 0) ? ("d=" + distNum.toFixed(3)) : "empty gallery";
      const $top = $('<div class="queue-item-top"></div>');
      $top.append($('<span class="tag"></span>').addClass(tagClass).text(tagText));
      $top.append($('<span class="queue-item-meta"></span>').text(distLabel));

      const $name = $('<div class="queue-item-name"></div>').text(entry.identity);
      $card.append($top).append($name);
      $queue.append($card);
    });
  }

  function renderFaceList(faces, pushToQueue) {
    if (pushToQueue === false || !faces || !faces.length) {
      return;
    }
    faces.forEach(function (face) {
      state.faceQueue.unshift({
        identity: face.identity,
        distance: face.distance,
        matched: Boolean(face.matched)
      });
    });
    if (state.faceQueue.length > MAX_QUEUE_ITEMS) {
      state.faceQueue.length = MAX_QUEUE_ITEMS;
    }
    renderQueue();
  }

  function clearResults(clearQueue) {
    state.faces = [];
    $("#overlay-layer").empty();
    $("#perf-readout").text("");
    if (clearQueue) {
      state.faceQueue = [];
      renderQueue();
    }
  }

  function renderOverlays(mediaEl, faces, sourceWidth, sourceHeight) {
    state.activeMediaEl = mediaEl;
    state.faces = faces || [];
    state.sourceWidth = sourceWidth || 0;
    state.sourceHeight = sourceHeight || 0;

    const $layer = $("#overlay-layer");
    $layer.empty();

    if (!state.showBoxes || !mediaEl || !faces || !faces.length || !sourceWidth || !sourceHeight) {
      return;
    }

    const stageEl = document.getElementById("media-stage");
    const stageRect = stageEl.getBoundingClientRect();
    const mediaRect = mediaEl.getBoundingClientRect();

    const scale = Math.min(mediaRect.width / sourceWidth, mediaRect.height / sourceHeight);
    const drawnWidth = sourceWidth * scale;
    const drawnHeight = sourceHeight * scale;
    const offsetX = (mediaRect.left - stageRect.left) + (mediaRect.width - drawnWidth) / 2;
    const offsetY = (mediaRect.top - stageRect.top) + (mediaRect.height - drawnHeight) / 2;

    faces.forEach(function (face) {
      const b = face.box;
      const left = offsetX + b.x * scale;
      const top = offsetY + b.y * scale;
      const width = b.width * scale;
      const height = b.height * scale;

      const $box = $('<div class="face-box"></div>');
      if (face.matched) {
        $box.addClass("is-matched");
      }
      $box.css({
        left: left + "px",
        top: top + "px",
        width: width + "px",
        height: height + "px"
      });

      const distNum = Number(face.distance);
      const distText = (Number.isFinite(distNum) && distNum >= 0) ? ("d=" + distNum.toFixed(3)) : "no gallery";
      const labelText = (face.matched ? face.identity : "[Unknown]") + " · " + distText;
      $box.append($('<span class="face-label"></span>').text(labelText));
      $layer.append($box);
    });
  }

  function showStageMedia(mediaId) {
    $("#image-preview, #video-preview, #webcam-preview").addClass("is-hidden");
    if (mediaId) {
      $("#" + mediaId).removeClass("is-hidden");
    }
  }

  function closeIntervalDropdowns() {
    $(".interval-dropdown .option-stack").addClass("is-hidden");
    $(".interval-dropdown .interval-trigger").attr("aria-expanded", "false");
  }

  function setInferenceInterval(val) {
    const parsed = Number(val);
    if (![2, 3, 4].includes(parsed)) {
      return;
    }
    state.inferenceInterval = parsed;
    const labels = {
      2: "Every 2nd frame",
      3: "Every 3rd frame",
      4: "Every 4th frame"
    };
    $(".interval-trigger-text").text(labels[parsed] || ("Every " + parsed + "th frame"));
    $(".option-stack .option-row-btn").each(function () {
      const selected = Number($(this).data("value")) === parsed;
      $(this)
        .toggleClass("is-selected", selected)
        .attr("aria-checked", selected ? "true" : "false");
    });
    closeIntervalDropdowns();
  }

  function switchMode(newMode) {
    if (state.mode === newMode) {
      return;
    }

    if (window.FaceWebcamMode && typeof window.FaceWebcamMode.stop === "function") {
      window.FaceWebcamMode.stop();
    }
    if (window.FaceGalleryMode && typeof window.FaceGalleryMode.stopCamera === "function") {
      window.FaceGalleryMode.stopCamera();
    }

    const videoEl = document.getElementById("video-preview");
    if (videoEl && !videoEl.paused) {
      videoEl.pause();
    }

    state.mode = newMode;
    $(".mode-btn").removeClass("is-active");
    $('.mode-btn[data-mode="' + newMode + '"]').addClass("is-active");

    $(".mode-panel").addClass("is-hidden");
    $("#panel-" + newMode).removeClass("is-hidden");

    clearResults(false);
    setStatus("idle", "");
    showStageMedia(null);
  }

  function refreshHealth() {
    api.health()
      .done(function (data) {
        state.health = data;
        if (data.inference_interval) {
          setInferenceInterval(data.inference_interval);
        }
      })
      .fail(function () {
        setStatus("error", "Recognition service is offline.");
      });
  }

  $(function () {
    $(".mode-btn").on("click", function () {
      closeIntervalDropdowns();
      switchMode($(this).data("mode"));
    });

    $(".interval-trigger").on("click", function (e) {
      e.stopPropagation();
      const $dropdown = $(this).closest(".interval-dropdown");
      const $menu = $dropdown.find(".option-stack");
      const willOpen = $menu.hasClass("is-hidden");
      closeIntervalDropdowns();
      if (willOpen) {
        $menu.removeClass("is-hidden");
        $(this).attr("aria-expanded", "true");
      }
    });

    $(".option-stack").on("click", ".option-row-btn", function (e) {
      e.stopPropagation();
      setInferenceInterval($(this).data("value"));
    });

    $(document).on("click", function () {
      closeIntervalDropdowns();
    });

    $("#popup-toast-close").on("click", hidePopup);

    $("#startup-start-btn").on("click", function () {
      $("#startup-modal").addClass("is-hidden");
    });

    $(document).on("keydown", function (e) {
      if (e.key === "Escape" && !$("#startup-modal").hasClass("is-hidden")) {
        $("#startup-modal").addClass("is-hidden");
      }
    });

    $("#overlay-toggle").on("change", function () {
      state.showBoxes = Boolean(this.checked);
      renderOverlays(state.activeMediaEl, state.faces, state.sourceWidth, state.sourceHeight);
    });

    $("#clear-all-btn").on("click", function () {
      clearResults(true);
      setStatus("idle", "");
    });

    $(window).on("resize", function () {
      if (state.activeMediaEl && state.faces.length) {
        renderOverlays(state.activeMediaEl, state.faces, state.sourceWidth, state.sourceHeight);
      }
    });

    refreshHealth();
  });

  return {
    state: state,
    api: api,
    parseApiError: parseApiError,
    setStatus: setStatus,
    clearResults: clearResults,
    renderFaceList: renderFaceList,
    renderOverlays: renderOverlays,
    showStageMedia: showStageMedia,
    refreshHealth: refreshHealth
  };
})(jQuery);
