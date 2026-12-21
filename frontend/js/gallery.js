/* Enrolment and Gallery management module */
(function ($, app) {
  "use strict";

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

    $filesInput.on("change", function () {
      const count = this.files ? this.files.length : 0;
      $("#enrol-files-name").text(
        count ? count + " file(s) selected" : "No files selected"
      );
      $("#enrol-clear-files").toggleClass("is-hidden", !count);
    });

    $("#enrol-clear-files").on("click", function () {
      $filesInput.val("");
      $("#enrol-files-name").text("No files selected");
      $(this).addClass("is-hidden");
    });

    $("#gallery-refresh-btn").on("click", loadGallery);

    $("#enrol-form").on("submit", function (e) {
      e.preventDefault();
      if (app.state.inFlight) {
        return;
      }

      const name = String($("#enrol-name-input").val() || "").trim();
      const files = $filesInput[0].files;

      if (!name) {
        app.setStatus("error", "Enter an identity name.");
        return;
      }
      if (!files || !files.length) {
        app.setStatus("error", "Select at least one face image sample.");
        return;
      }

      const formData = new FormData();
      formData.append("identity", name);
      for (let i = 0; i < files.length; i++) {
        formData.append("files", files[i]);
      }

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
          $("#enrol-files-name").text("No files selected");
          $("#enrol-clear-files").addClass("is-hidden");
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

    loadGallery();
  });
})(jQuery, window.FaceApp);
