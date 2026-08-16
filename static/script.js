document.addEventListener("DOMContentLoaded", function () {

    const startButton = document.getElementById("start-camera");
    const stopButton = document.getElementById("stop-camera");

    const cameraFeed = document.getElementById("camera-feed");
    const cameraPlaceholder = document.getElementById("camera-placeholder");

    const cameraStatus = document.getElementById("camera-status");
    const cameraMessage = document.getElementById("camera-message");

    const displayPeople = document.getElementById("display-people");
    const displayAvailable = document.getElementById("display-available");
    const displayPercentage = document.getElementById("display-percentage");
    const displayStatus = document.getElementById("display-status");

    const progressBar = document.getElementById("progress-bar");
    const progressText = document.getElementById("progress-text");

    let countTimer = null;


    // ==================================================
    // START CAMERA
    // ==================================================

    startButton.addEventListener("click", async function () {

        cameraMessage.textContent = "Starting camera...";

        try {

            const response = await fetch("/start_camera");

            const data = await response.json();

            console.log("Start camera:", data);

            if (data.status === "success") {

                // Show camera feed
                cameraFeed.src = "/video_feed?" + new Date().getTime();

                cameraFeed.style.display = "block";
                cameraPlaceholder.style.display = "none";

                cameraStatus.textContent = "CAMERA RUNNING";
                cameraStatus.classList.remove("stopped");
                cameraStatus.classList.add("running");

                cameraMessage.textContent = "Camera started successfully.";

                startButton.disabled = true;
                stopButton.disabled = false;

                // Start reading occupancy
                startCountUpdates();

            } else {

                cameraMessage.textContent =
                    data.message || "Camera could not be started.";

            }

        } catch (error) {

            console.error("Camera error:", error);

            cameraMessage.textContent =
                "Unable to connect to camera server.";

        }

    });


    // ==================================================
    // STOP CAMERA
    // ==================================================

    stopButton.addEventListener("click", async function () {

        try {

            const response = await fetch("/stop_camera");

            const data = await response.json();

            console.log("Stop camera:", data);

        } catch (error) {

            console.error("Stop camera error:", error);

        }


        // Stop displaying feed
        cameraFeed.src = "";

        cameraFeed.style.display = "none";
        cameraPlaceholder.style.display = "flex";

        cameraStatus.textContent = "CAMERA STOPPED";

        cameraStatus.classList.remove("running");
        cameraStatus.classList.add("stopped");

        cameraMessage.textContent = "Camera stopped.";

        startButton.disabled = false;
        stopButton.disabled = true;

        stopCountUpdates();

    });


    // ==================================================
    // UPDATE PEOPLE COUNT
    // ==================================================

    function startCountUpdates() {

        stopCountUpdates();

        updateCount();

        countTimer = setInterval(function () {

            updateCount();

        }, 500);

    }


    function stopCountUpdates() {

        if (countTimer !== null) {

            clearInterval(countTimer);

            countTimer = null;

        }

    }


    async function updateCount() {

        try {

            const response = await fetch(
                "/person_count?t=" + new Date().getTime()
            );

            const data = await response.json();

            console.log("Occupancy:", data);


            // PEOPLE INSIDE
            if (displayPeople) {

                displayPeople.textContent = data.people;

            }


            // AVAILABLE
            if (displayAvailable) {

                displayAvailable.textContent = data.available;

            }


            // PERCENTAGE
            if (displayPercentage) {

                displayPercentage.textContent =
                    data.percentage + "%";

            }


            // STATUS
            if (displayStatus) {

                displayStatus.textContent =
                    data.status;

                displayStatus.classList.remove(
                    "available",
                    "limited",
                    "full"
                );


                if (data.status === "FULL") {

                    displayStatus.classList.add("full");

                } else if (data.status === "LIMITED") {

                    displayStatus.classList.add("limited");

                } else {

                    displayStatus.classList.add("available");

                }

            }


            // PROGRESS BAR
            if (progressBar) {

                let percentage = data.percentage;

                if (percentage < 0) {
                    percentage = 0;
                }

                if (percentage > 100) {
                    percentage = 100;
                }

                progressBar.style.width =
                    percentage + "%";

            }


            // PROGRESS TEXT
            if (progressText) {

                progressText.textContent =
                    data.percentage + "%";

            }

        } catch (error) {

            console.error(
                "Occupancy update error:",
                error
            );

        }

    }


    // ==================================================
    // INITIAL BUTTON STATE
    // ==================================================

    stopButton.disabled = true;

    cameraFeed.style.display = "none";

});