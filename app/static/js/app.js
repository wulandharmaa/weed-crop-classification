(() => {

    // ======================================================
    // 1. AMBIL ELEMEN HTML
    // ======================================================

    const input = document.getElementById("image-input");
    const dropzone = document.getElementById("dropzone");
    const preview = document.getElementById("upload-preview");

    const placeholder = document.getElementById(
        "upload-placeholder"
    );

    const select = document.getElementById("model-select");

    const selectedModel = document.getElementById(
        "selected-model-key"
    );

    const form = document.getElementById("inference-form");

    const submit = document.getElementById("submit-button");


    // ======================================================
    // 2. ATUR PROGRESS BAR
    // ======================================================

    function updateProgressBars() {

        const progressBars = document.querySelectorAll(
            "[data-width]"
        );

        progressBars.forEach((element) => {

            const rawValue = element.getAttribute(
                "data-width"
            );

            const value = Number(rawValue);

            if (!Number.isFinite(value)) {
                element.style.width = "0%";
                return;
            }

            // Batasi nilai antara 0 sampai 100

            const safeValue = Math.max(
                0,
                Math.min(100, value)
            );

            element.style.width = `${safeValue}%`;

        });

    }


    // Jalankan ketika halaman selesai dimuat

    updateProgressBars();


    // ======================================================
    // 3. VALIDASI ELEMEN UPLOAD
    // ======================================================

    if (!input || !dropzone) {
        return;
    }


    // ======================================================
    // 4. FUNGSI PREVIEW GAMBAR
    // ======================================================

    function showFile(file) {

        if (!file) {
            return;
        }

        // Validasi jenis file

        const allowedTypes = [
            "image/jpeg",
            "image/png",
            "image/webp"
        ];

        if (!allowedTypes.includes(file.type)) {

            alert(
                "Format gambar harus JPG, PNG, atau WEBP."
            );

            input.value = "";

            return;
        }


        // Validasi ukuran maksimal 12 MB

        const maxSize = 12 * 1024 * 1024;

        if (file.size > maxSize) {

            alert(
                "Ukuran gambar maksimal 12 MB."
            );

            input.value = "";

            return;
        }


        // Membaca gambar

        const reader = new FileReader();


        reader.onload = (event) => {

            preview.src = event.target.result;

            dropzone.classList.add(
                "has-image"
            );

            if (placeholder) {

                placeholder.setAttribute(
                    "aria-hidden",
                    "true"
                );

            }

        };


        reader.onerror = () => {

            alert(
                "Gagal membaca gambar. Silakan pilih gambar lain."
            );

        };


        reader.readAsDataURL(file);

    }


    // ======================================================
    // 5. PILIH GAMBAR DARI PERANGKAT
    // ======================================================

    input.addEventListener(
        "change",
        () => {

            const file = input.files[0];

            showFile(file);

        }
    );


    // ======================================================
    // 6. DRAG AND DROP
    // ======================================================

    const dragEvents = [
        "dragenter",
        "dragover"
    ];


    dragEvents.forEach((eventName) => {

        dropzone.addEventListener(
            eventName,
            (event) => {

                event.preventDefault();

                event.stopPropagation();

                dropzone.classList.add(
                    "is-dragging"
                );

            }
        );

    });


    // ======================================================
    // 7. HAPUS EFEK DRAG
    // ======================================================

    const leaveEvents = [
        "dragleave",
        "drop"
    ];


    leaveEvents.forEach((eventName) => {

        dropzone.addEventListener(
            eventName,
            (event) => {

                event.preventDefault();

                event.stopPropagation();

                dropzone.classList.remove(
                    "is-dragging"
                );

            }
        );

    });


    // ======================================================
    // 8. PROSES DRAG AND DROP
    // ======================================================

    dropzone.addEventListener(
        "drop",
        (event) => {

            const file = event.dataTransfer.files[0];

            if (!file) {
                return;
            }


            // Validasi file sebelum dimasukkan ke input

            const allowedTypes = [
                "image/jpeg",
                "image/png",
                "image/webp"
            ];

            if (!allowedTypes.includes(file.type)) {

                alert(
                    "Format gambar harus JPG, PNG, atau WEBP."
                );

                return;
            }


            const maxSize = 12 * 1024 * 1024;

            if (file.size > maxSize) {

                alert(
                    "Ukuran gambar maksimal 12 MB."
                );

                return;
            }


            // Masukkan file ke input HTML

            const transfer = new DataTransfer();

            transfer.items.add(file);

            input.files = transfer.files;


            // Tampilkan preview

            showFile(file);

        }
    );


    // ======================================================
    // 9. PEMILIHAN MODEL
    // ======================================================

    if (select && selectedModel) {

        select.addEventListener(
            "change",
            () => {

                selectedModel.value = select.value;

            }
        );

    }


    // ======================================================
    // 10. INDIKATOR PROSES KLASIFIKASI
    // ======================================================

    if (form && submit) {

        form.addEventListener(
            "submit",
            (event) => {

                // Pastikan pengguna sudah memilih gambar

                if (!input.files || !input.files.length) {

                    event.preventDefault();

                    alert(
                        "Silakan pilih gambar terlebih dahulu."
                    );

                    return;

                }


                // Nonaktifkan tombol selama proses

                submit.disabled = true;


                const buttonText = submit.querySelector(
                    "span"
                );


                if (buttonText) {

                    buttonText.textContent =
                        "Memproses gambar...";

                }

            }
        );

    }


})();