document.addEventListener('DOMContentLoaded', () => {
    // --- 上传图片相关逻辑 ---
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const previewImage = document.getElementById('previewImage');
    const uploadPlaceholder = document.querySelector('.upload-placeholder');
    const uploadPredictBtn = document.getElementById('uploadPredictBtn');
    const clearUploadBtn = document.getElementById('clearUploadBtn');
    const uploadResult = document.querySelector('#uploadResult .value');

    // 保存当前文件（支持拖拽和点击上传）
    let currentFile = null;

    // 点击上传
    uploadArea.addEventListener('click', (e) => {
        if (e.target === clearUploadBtn || e.target === uploadPredictBtn) return;
        fileInput.click();
    });

    // 拖拽上传
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            currentFile = file;
            handleFile(file);
        }
    });

    // 文件选择处理
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            currentFile = e.target.files[0];
            handleFile(currentFile);
        }
    });

    function handleFile(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewImage.hidden = false;
            uploadPlaceholder.hidden = true;
            uploadPredictBtn.disabled = false;
            uploadResult.textContent = '--';
        };
        reader.readAsDataURL(file);
    }

    // 清除上传
    clearUploadBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        currentFile = null;
        previewImage.src = '';
        previewImage.hidden = true;
        uploadPlaceholder.hidden = false;
        uploadPredictBtn.disabled = true;
        uploadResult.textContent = '--';
    });

    // 上传识别
    uploadPredictBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        if (!currentFile) {
            uploadResult.textContent = '请先选择图片';
            return;
        }

        uploadResult.textContent = '识别中...';
        
        const formData = new FormData();
        formData.append('file', currentFile);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();
            if (response.ok) {
                uploadResult.textContent = data.result || '无法识别';
            } else {
                uploadResult.textContent = '错误';
                console.error(data.error || '识别失败');
            }
        } catch (error) {
            console.error('Error:', error);
            uploadResult.textContent = '网络错误';
        }
    });


    // --- 手写板相关逻辑 ---
    const canvas = document.getElementById('drawingBoard');
    const ctx = canvas.getContext('2d');
    const canvasPredictBtn = document.getElementById('canvasPredictBtn');
    const clearCanvasBtn = document.getElementById('clearCanvasBtn');
    const canvasResult = document.querySelector('#canvasResult .value');

    let isDrawing = false;
    let lastX = 0;
    let lastY = 0;

    // 初始化画布背景为白色（为了方便预处理反转）
    // 或者我们保持黑色背景白色画笔（模拟MNIST原始数据）
    // 项目中预处理是：输入图片 -> 转灰度 -> 反转（假设白底黑字转为黑底白字）
    // 所以如果我们直接画黑底白字，预处理时反转就会变成白底黑字（错误）。
    // 所以应该：
    // 1. 画白底黑字 -> 预处理反转 -> 黑底白字 (正确)
    // 2. 画黑底白字 -> 预处理不反转 (需要修改后端逻辑)
    // 为了兼容现有后端逻辑（针对白底黑字图片），我们应该在画布上画"白底黑字"。
    
    function initCanvas() {
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.lineWidth = 15; // 笔触粗细
        ctx.lineCap = 'round';
        ctx.strokeStyle = 'black';
    }
    
    initCanvas();

    // 鼠标/触摸事件
    function startDrawing(e) {
        isDrawing = true;
        [lastX, lastY] = getCoordinates(e);
    }

    function draw(e) {
        if (!isDrawing) return;
        e.preventDefault(); // 防止触摸滚动
        const [x, y] = getCoordinates(e);

        ctx.beginPath();
        ctx.moveTo(lastX, lastY);
        ctx.lineTo(x, y);
        ctx.stroke();
        [lastX, lastY] = [x, y];
    }

    function stopDrawing() {
        isDrawing = false;
    }

    function getCoordinates(e) {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return [clientX - rect.left, clientY - rect.top];
    }

    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseout', stopDrawing);

    canvas.addEventListener('touchstart', startDrawing);
    canvas.addEventListener('touchmove', draw);
    canvas.addEventListener('touchend', stopDrawing);

    // 清除画布
    clearCanvasBtn.addEventListener('click', () => {
        initCanvas();
        canvasResult.textContent = '--';
    });

    // 画布识别
    canvasPredictBtn.addEventListener('click', async () => {
        canvasResult.textContent = '识别中...';
        
        // 获取 base64 数据
        const imageData = canvas.toDataURL('image/png');

        try {
            const response = await fetch('/predict_canvas', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ image: imageData })
            });
            const data = await response.json();
            if (response.ok) {
                canvasResult.textContent = data.result;
            } else {
                canvasResult.textContent = '错误';
                alert(data.error || '识别失败');
            }
        } catch (error) {
            console.error('Error:', error);
            canvasResult.textContent = '错误';
        }
    });
});
