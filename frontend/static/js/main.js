document.addEventListener('DOMContentLoaded', () => {
    const uploadInput = document.getElementById('image-upload');
    const displayFrame = document.getElementById('display-frame');
    const toggleCamera = document.getElementById('toggle-camera');
    const resultsContainer = document.getElementById('results-container');
    const patternCount = document.getElementById('pattern-count');
    const avgConfidence = document.getElementById('avg-confidence');
    const latencyInfo = document.getElementById('latency');
    const resolutionInfo = document.getElementById('resolution-info');
    const modelStatus = document.getElementById('model-status');

    let isCameraActive = false;

    // Fetch system status on load
    const checkStatus = async () => {
        try {
            const resp = await fetch('/api/status');
            const data = await resp.json();
            if (data.status === 'Operational') {
                modelStatus.textContent = `Model: ${data.model_loaded ? 'Ready' : 'Error'}`;
            }
        } catch (e) {
            modelStatus.textContent = 'Model: Backend Unreachable';
        }
    };
    checkStatus();

    // Handle Image Upload
    uploadInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        // Visual feedback
        displayFrame.style.opacity = '0.5';
        const startTime = performance.now();

        const formData = new FormData();
        formData.append('image', file);

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            const endTime = performance.now();
            
            // Update UI
            updateDashboard(data, endTime - startTime);
            displayFrame.src = data.processed_image;
            displayFrame.style.opacity = '1';
            resolutionInfo.textContent = `${data.metadata.width} x ${data.metadata.height} | STATIC_UPLOAD`;

            // Reset camera state if active
            if (isCameraActive) {
                isCameraActive = false;
                toggleCamera.innerHTML = `
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                        <circle cx="12" cy="13" r="4"/>
                    </svg>
                    Real-time (MJPEG)`;
            }

        } catch (error) {
            console.error('Analysis failed:', error);
            alert('Error processing image. Ensure the backend is running.');
            displayFrame.style.opacity = '1';
        }
    });

    // Toggle Real-time Camera Feed (MJPEG Stream)
    toggleCamera.addEventListener('click', () => {
        isCameraActive = !isCameraActive;

        if (isCameraActive) {
            displayFrame.src = '/video_feed';
            toggleCamera.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>
                    <line x1="9" y1="9" x2="15" y2="15"/>
                    <line x1="15" y1="9" x2="9" y2="15"/>
                </svg>
                Stop Real-time`;
            resolutionInfo.textContent = `640 x 480 | LIVE_MJPEG_FEED`;
        } else {
            displayFrame.src = "https://images.unsplash.com/photo-1542831371-29b0f74f9713?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80";
            toggleCamera.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>
                    <circle cx="12" cy="13" r="4"/>
                </svg>
                Real-time (MJPEG)`;
            resolutionInfo.textContent = `Inert Viewport`;
        }
    });

    function updateDashboard(data, latency) {
        // Update stats
        patternCount.textContent = data.results.length;
        latencyInfo.textContent = `${Math.round(latency)}ms`;

        if (data.results.length > 0) {
            const sumConf = data.results.reduce((acc, curr) => acc + curr.confidence, 0);
            avgConfidence.textContent = `${Math.round((sumConf / data.results.length) * 100)}%`;
        } else {
            avgConfidence.textContent = '0%';
        }

        // Update findings list
        resultsContainer.innerHTML = '';
        if (data.results.length === 0) {
            resultsContainer.innerHTML = '<div class="result-row">No patterns identified.</div>';
            return;
        }

        data.results.forEach(res => {
            const row = document.createElement('div');
            row.className = 'result-row';
            row.innerHTML = `
                <div class="info">
                    <strong>${res.shape}</strong>
                    <span style="font-size: 0.7rem; color: var(--text-secondary); display: block;">Conf: ${(res.confidence * 100).toFixed(1)}%</span>
                </div>
                <span class="status status-${res.status.toLowerCase()}">${res.status}</span>
            `;
            resultsContainer.appendChild(row);
        });
    }

    // Reset View
    document.getElementById('reset-view').addEventListener('click', () => {
        location.reload();
    });
});
