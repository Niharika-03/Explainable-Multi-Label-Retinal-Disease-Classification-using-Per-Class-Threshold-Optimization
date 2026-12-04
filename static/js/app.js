document.addEventListener("DOMContentLoaded", function () {
    "use strict";

    // --------------------------------------------------
    // IMAGE UPLOAD VALIDATION AND PREVIEW
    // --------------------------------------------------
    const imageInput = document.getElementById("retinal_image");
    const previewContainer = document.getElementById("imagePreviewContainer");
    const previewImage = document.getElementById("imagePreview");
    const MAX_FILE_SIZE = 12 * 1024 * 1024;
    const ALLOWED_TYPES = ["image/jpeg", "image/png"];

    if (imageInput) {
        imageInput.addEventListener("change", function () {
            const file = this.files && this.files.length ? this.files[0] : null;

            if (!file) {
                if (previewContainer) previewContainer.style.display = "none";
                if (previewImage) previewImage.removeAttribute("src");
                return;
            }

            if (!ALLOWED_TYPES.includes(file.type)) {
                alert("Please select a JPG, JPEG or PNG image.");
                this.value = "";
                if (previewContainer) previewContainer.style.display = "none";
                return;
            }

            if (file.size > MAX_FILE_SIZE) {
                alert("The image must be smaller than 12 MB.");
                this.value = "";
                if (previewContainer) previewContainer.style.display = "none";
                return;
            }

            const reader = new FileReader();

            reader.onload = function (event) {
                if (previewImage && previewContainer) {
                    previewImage.src = event.target.result;
                    previewContainer.style.display = "block";
                }
            };

            reader.onerror = function () {
                alert("Could not read the selected image. Please try again.");
                imageInput.value = "";
            };

            reader.readAsDataURL(file);
        });
    }

    // --------------------------------------------------
    // LOADING STATE FOR FORMS
    // --------------------------------------------------
    document.querySelectorAll("form[data-loading-form]").forEach(function (form) {
        form.addEventListener("submit", function () {
            const submitButton = form.querySelector('button[type="submit"]');

            if (submitButton && !submitButton.disabled) {
                submitButton.disabled = true;
                submitButton.dataset.originalText = submitButton.innerHTML;
                submitButton.innerHTML =
                    '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Processing...';
            }
        });
    });

    // --------------------------------------------------
    // TABLE SEARCH
    // --------------------------------------------------
    document.querySelectorAll("[data-table-search]").forEach(function (searchInput) {
        searchInput.addEventListener("input", function () {
            const targetSelector = searchInput.getAttribute("data-table-search");
            const table = document.querySelector(targetSelector);

            if (!table) return;

            const query = searchInput.value.toLowerCase().trim();

            table.querySelectorAll("tbody tr").forEach(function (row) {
                row.style.display = row.textContent.toLowerCase().includes(query)
                    ? ""
                    : "none";
            });
        });
    });

    // --------------------------------------------------
    // AUTO-DISMISS FLASH MESSAGES
    // --------------------------------------------------
    document.querySelectorAll("[data-auto-dismiss]").forEach(function (message) {
        window.setTimeout(function () {
            if (message && message.parentNode) {
                message.style.transition = "opacity 0.4s ease";
                message.style.opacity = "0";

                window.setTimeout(function () {
                    if (message.parentNode) {
                        message.remove();
                    }
                }, 450);
            }
        }, 5000);
    });

    // --------------------------------------------------
    // SMOOTH SCROLL FOR INTERNAL LINKS
    // --------------------------------------------------
    document.querySelectorAll('a[href^="#"]').forEach(function (link) {
        link.addEventListener("click", function (event) {
            const targetId = link.getAttribute("href");
            if (!targetId || targetId === "#") return;

            const target = document.querySelector(targetId);

            if (target) {
                event.preventDefault();
                target.scrollIntoView({
                    behavior: "smooth",
                    block: "start"
                });
            }
        });
    });
});