// Canvas drawing functionality
const canvas = document.getElementById('drawCanvas');
const ctx = canvas.getContext('2d');
let isDrawing = false;
let lastX = 0;
let lastY = 0;

// Set initial canvas state
ctx.fillStyle = '#ffffff';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = '#000000';
ctx.lineJoin = 'round';
ctx.lineCap = 'round';

// Update stroke width
document.getElementById('strokeWidth').addEventListener('input', (e) => {
    ctx.lineWidth = e.target.value;
});

// Set initial line width
ctx.lineWidth = 8;

// Mouse events
canvas.addEventListener('mousedown', startDrawing);
canvas.addEventListener('mousemove', draw);
canvas.addEventListener('mouseup', stopDrawing);
canvas.addEventListener('mouseout', stopDrawing);

// Touch events
canvas.addEventListener('touchstart', handleTouch);
canvas.addEventListener('touchmove', handleTouch);
canvas.addEventListener('touchend', stopDrawing);

function startDrawing(e) {
    isDrawing = true;
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function draw(e) {
    if (!isDrawing) return;
    
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
    
    [lastX, lastY] = [e.offsetX, e.offsetY];
}

function stopDrawing() {
    isDrawing = false;
}

function handleTouch(e) {
    e.preventDefault();
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    const x = touch.clientX - rect.left;
    const y = touch.clientY - rect.top;
    
    if (e.type === 'touchstart') {
        isDrawing = true;
        [lastX, lastY] = [x, y];
    } else if (e.type === 'touchmove' && isDrawing) {
        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();
        [lastX, lastY] = [x, y];
    }
}

function clearCanvas() {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

// Tab switching
function switchTab(tab) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));
    
    if (tab === 'draw') {
        document.querySelector('.tab-btn:first-child').classList.add('active');
        document.getElementById('draw-section').classList.add('active');
    } else {
        document.querySelector('.tab-btn:last-child').classList.add('active');
        document.getElementById('upload-section').classList.add('active');
    }
    
    hideResult();
}

// Upload functionality
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('preview-container');
const preview = document.getElementById('preview');

uploadArea.addEventListener('click', () => fileInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.style.background = '#f0f0f0';
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.style.background = '#ffffff';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.style.background = '#ffffff';
    const file = e.dataTransfer.files[0];
    handleFile(file);
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    handleFile(file);
});

function handleFile(file) {
    if (file && file.type.startsWith('image/')) {
        const reader = new FileReader();
        reader.onload = (e) => {
            preview.src = e.target.result;
            uploadArea.style.display = 'none';
            previewContainer.style.display = 'block';
        };
        reader.readAsDataURL(file);
    }
}

// Prediction functions
function predictCanvas() {
    console.log('predictCanvas called');
    const dataURL = canvas.toDataURL('image/png');
    predict(dataURL, 'canvas');
}

function predictUpload() {
    console.log('predictUpload called');
    const dataURL = preview.src;
    predict(dataURL, 'upload');
}

function predict(imageData, type) {
    console.log('predict called with type:', type);
    showLoading();
    
    const formData = new FormData();
    
    if (type === 'canvas') {
        formData.append('image', imageData);
        console.log('Sending canvas prediction request...');
        fetch('/predict/canvas', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            console.log('Response received:', response.status);
            return response.json();
        })
        .then(data => {
            console.log('Data received:', data);
            displayResult(data);
        })
        .catch(error => {
            console.error('Error in canvas prediction:', error);
            showError('Error: ' + error.message);
        });
    } else {
        console.log('Sending upload prediction request...');
        fetch(imageData)
            .then(res => res.blob())
            .then(blob => {
                formData.append('file', blob, 'upload.png');
                return fetch('/predict/upload', {
                    method: 'POST',
                    body: formData
                });
            })
            .then(response => {
                console.log('Response received:', response.status);
                return response.json();
            })
            .then(data => {
                console.log('Data received:', data);
                displayResult(data);
            })
            .catch(error => {
                console.error('Error in upload prediction:', error);
                showError('Error: ' + error.message);
            });
    }
}

function showLoading() {
    console.log('showLoading called');
    document.getElementById('loading').style.display = 'block';
    document.getElementById('result').style.display = 'none';
    document.getElementById('error').style.display = 'none';
    document.getElementById('predictBtn').disabled = true;
}

function hideLoading() {
    console.log('hideLoading called');
    document.getElementById('loading').style.display = 'none';
    document.getElementById('predictBtn').disabled = false;
}

function displayResult(data) {
    console.log('displayResult called with data:', data);
    hideLoading();
    
    if (!data.success) {
        console.error('Prediction failed:', data.error);
        showError(data.error);
        return;
    }
    
    console.log('Displaying prediction:', data.predicted_class, 'confidence:', data.confidence);
    document.getElementById('predictedClass').textContent = data.predicted_class;
    
    const confidence = (data.confidence * 100).toFixed(1);
    document.getElementById('confidenceFill').style.width = confidence + '%';
    document.getElementById('confidenceText').textContent = confidence + '%';
    
    const top3Container = document.getElementById('top3');
    top3Container.innerHTML = '<h3>Top 3:</h3>';
    
    data.top3.forEach((item, index) => {
        const itemDiv = document.createElement('div');
        itemDiv.className = 'top3-item';
        itemDiv.innerHTML = `
            <span class="top3-class">${index + 1}. ${item.class}</span>
            <span class="top3-confidence">${(item.confidence * 100).toFixed(1)}%</span>
        `;
        top3Container.appendChild(itemDiv);
    });
    
    document.getElementById('result').style.display = 'block';
    console.log('Result displayed successfully');
}

function showError(message) {
    console.error('showError called:', message);
    hideLoading();
    document.getElementById('errorMessage').textContent = message;
    document.getElementById('error').style.display = 'block';
}

function hideResult() {
    console.log('hideResult called');
    document.getElementById('result').style.display = 'none';
    document.getElementById('error').style.display = 'none';
}

function tryAgain() {
    console.log('tryAgain called');
    hideResult();
    clearCanvas();
    uploadArea.style.display = 'block';
    previewContainer.style.display = 'none';
    fileInput.value = '';
}
