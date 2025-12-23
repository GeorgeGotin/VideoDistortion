// API базовые функции
const API_BASE = '';

async function apiCall(endpoint, method='GET', data=null) {
    try {
        const options = {
            method,
            headers: {'Content-Type': 'application/json'}
        };
        if (data) options.body = JSON.stringify(data);
        
        const response = await fetch(`${API_BASE}${endpoint}`, options);
        return await response.json();
    } catch (error) {
        console.error('API Error:', error);
        return {error: error.message};
    }
}

// Проверка статуса
async function checkStatus() {
    try {
        const data = await apiCall('/api/health');
        const indicator = document.getElementById('status-indicator');
        if (data.status === 'healthy') {
            indicator.textContent = 'All Services Healthy';
            indicator.className = 'status-item healthy';
        } else {
            indicator.textContent = 'Some Services Unhealthy';
            indicator.className = 'status-item unhealthy';
        }
    } catch (error) {
        document.getElementById('status-indicator').textContent = 'Connection Error';
        document.getElementById('status-indicator').className = 'status-item unhealthy';
    }
}

// Загрузка статистики данных
async function loadDataStats() {
    const resultDiv = document.getElementById('stats-result');
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Загрузка...';
    
    const data = await apiCall('/api/data/stats');
    if (data.error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `<strong>Ошибка:</strong> ${data.error}`;
    } else {
        resultDiv.className = 'result success';
        resultDiv.innerHTML = `
            <strong>Статистика данных:</strong><br>
            Всего сырых записей: ${data.total_raw_records || 0}<br>
            Обучающих записей: ${data.total_train_records || 0}<br>
            Тестовых записей: ${data.total_test_records || 0}<br>
            Количество зафиксированных батчей: ${data.num_batches || 0}<br>
            <details><summary>Батчи (${data.batches ? data.batches.length : 0})</summary><pre>${JSON.stringify(data.batches || [], null, 2)}</pre></details>
        `;
    }
}

// Сбор и фиксация батча
async function collectAndFixBatch() {
    const batchSize = parseInt(document.getElementById('batch-size').value);
    const offset = parseInt(document.getElementById('offset').value);
    const testSize = parseFloat(document.getElementById('test-size').value) || 0.2;
    const resultDiv = document.getElementById('collect-result');
    
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Сбор и фиксация батча...';
    
    // Единый запрос: сбор и фиксация батча
    const result = await apiCall('/api/collect_and_fix', 'POST', {
        batch_size: batchSize,
        offset: offset,
        test_size: testSize
    });
    
    if (result.error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `<strong>Ошибка:</strong> ${result.error}`;
    } else {
        resultDiv.className = 'result success';
        resultDiv.innerHTML = `
            <strong>Батч зафиксирован!</strong><br>
            ID батча: ${result.batch_id}<br>
            Размер батча: ${result.batch_size}<br>
            Обучающих записей: ${result.train_size}<br>
            Тестовых записей: ${result.test_size}<br>
            Дрифт обнаружен: ${result.drift_info?.drift_detected ? 'Да' : 'Нет'}<br>
            Дрифт score: ${result.drift_info?.drift_score?.toFixed(4) || 'N/A'}
        `;
        loadDataStats();
    }
}

// Обучение модели с нуля
async function trainFromScratch() {
    const modelName = document.getElementById('new-model-name').value;
    const targetCol = document.getElementById('target-col').value;
    const modelType = document.getElementById('model-type').value;
    const useGridsearch = document.getElementById('use-gridsearch').checked;
    const resultDiv = document.getElementById('train-result');
    
    if (!modelName || !targetCol) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Заполните название модели и целевую колонку';
        return;
    }
    
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Обучение модели...';
    
    const data = await apiCall('/api/train', 'POST', {
        model_name: modelName,
        target: targetCol,
        model_type: modelType,
        use_gridsearch: useGridsearch,
        train_data_source: 'all'
    });
    
    if (data.error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `<strong>Ошибка:</strong> ${data.error}`;
    } else {
        resultDiv.className = 'result success';
        resultDiv.innerHTML = `
            <strong>Модель обучена!</strong><br>
            Название: ${data.model_name}<br>
            Версия: ${data.version}<br>
            Тип: ${data.model_type}<br>
            Точность: ${data.accuracy ? (data.accuracy * 100).toFixed(2) + '%' : 'N/A'}<br>
            Размер обучающей выборки: ${data.train_size}
        `;
        loadModels();
    }
}

// Загрузка списка моделей
async function loadModels() {
    const data = await apiCall('/api/models');
    const models = data.models || [];
    
    // Обновление чекбоксов для дообучения
    const retrainDiv = document.getElementById('models-checkboxes');
    const testDiv = document.getElementById('test-models-checkboxes');
    const predictSelect = document.getElementById('predict-model');
    
    retrainDiv.innerHTML = '';
    testDiv.innerHTML = '';
    predictSelect.innerHTML = '<option value="">Выберите модель...</option>';
    
    const modelsListDiv = document.getElementById('models-list');
    let html = '<table><tr><th>Модель</th><th>Версия</th><th>Тип</th><th>Точность</th><th>Батчи обучения</th><th>Действия</th></tr>';
    
    models.forEach(modelGroup => {
        const modelName = modelGroup.model_name;
        const latestVersion = modelGroup.latest_version;
        
        modelGroup.versions.forEach(version => {
            const versionNum = version.version;
            const isLatest = versionNum === latestVersion;
            
            // Чекбоксы
            const checkboxId1 = `retrain-${modelName}-v${versionNum}`;
            const checkboxId2 = `test-${modelName}-v${versionNum}`;
            
            retrainDiv.innerHTML += `
                <div class="checkbox-item">
                    <input type="checkbox" id="${checkboxId1}" value="${modelName}" data-version="${versionNum}">
                    <label for="${checkboxId1}">${modelName} v${versionNum}${isLatest ? ' (latest)' : ''}</label>
                </div>
            `;
            
            testDiv.innerHTML += `
                <div class="checkbox-item">
                    <input type="checkbox" id="${checkboxId2}" value="${modelName}" data-version="${versionNum}">
                    <label for="${checkboxId2}">${modelName} v${versionNum}${isLatest ? ' (latest)' : ''}</label>
                </div>
            `;
            
            if (isLatest) {
                predictSelect.innerHTML += `<option value="${modelName}" data-version="${versionNum}">${modelName} v${versionNum}</option>`;
            }
            
            // Таблица
            const trainedBatches = version.trained_on_batches || [];
            const batchesInfo = trainedBatches.length > 0 ? `Батчи: ${trainedBatches.join(', ')}` : 'Нет данных';
            html += `
                <tr>
                    <td>${modelName}</td>
                    <td>${versionNum}${isLatest ? ' (latest)' : ''}</td>
                    <td>${version.model_type || 'N/A'}</td>
                    <td>${version.accuracy ? (version.accuracy * 100).toFixed(2) + '%' : 'N/A'}</td>
                    <td>${batchesInfo}</td>
                    <td>
                        <button onclick="deleteModel('${modelName}', ${versionNum})">Удалить</button>
                        <button onclick="showModelSummary('${modelName}', ${versionNum})">Инфо</button>
                    </td>
                </tr>
            `;
        });
    });
    
    html += '</table>';
    modelsListDiv.innerHTML = html;
}

// Дообучение моделей
async function retrainModels() {
    const batchId = parseInt(document.getElementById('retrain-batch-id').value);
    const resultDiv = document.getElementById('retrain-result');
    
    if (!batchId) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Укажите ID батча';
        return;
    }
    
    const checkboxes = document.querySelectorAll('#models-checkboxes input[type="checkbox"]:checked');
    if (checkboxes.length === 0) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Выберите хотя бы одну модель';
        return;
    }
    
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Дообучение моделей...';
    
    const results = [];
    for (const checkbox of checkboxes) {
        const modelName = checkbox.value;
        const version = checkbox.dataset.version;
        
        const data = await apiCall('/api/retrain', 'POST', {
            model_name: modelName,
            version: version,
            batch_id: batchId
        });
        
        results.push({model: modelName, version: version, result: data});
    }
    
    let html = '<strong>Результаты дообучения:</strong><br>';
    results.forEach(r => {
        if (r.result.error) {
            html += `${r.model} v${r.version}: <span style="color:red">Ошибка - ${r.result.error}</span><br>`;
        } else {
            html += `${r.model} v${r.version}: Новая версия ${r.result.new_version}, точность: ${r.result.accuracy ? (r.result.accuracy * 100).toFixed(2) + '%' : 'N/A'}<br>`;
        }
    });
    
    resultDiv.className = 'result success';
    resultDiv.innerHTML = html;
    loadModels();
}

// Тестирование моделей
async function testModels() {
    const testType = document.getElementById('test-type').value;
    const batchId = testType === 'batch' ? parseInt(document.getElementById('test-batch-id').value) : null;
    const resultDiv = document.getElementById('test-result');
    
    if (testType === 'batch' && !batchId) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Укажите ID батча';
        return;
    }
    
    const checkboxes = document.querySelectorAll('#test-models-checkboxes input[type="checkbox"]:checked');
    if (checkboxes.length === 0) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Выберите хотя бы одну модель';
        return;
    }
    
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Тестирование моделей...';
    
    const results = [];
    for (const checkbox of checkboxes) {
        const modelName = checkbox.value;
        const version = checkbox.dataset.version;
        
        let data;
        if (testType === 'all') {
            data = await apiCall('/api/test/all', 'POST', {model_name: modelName, version: version});
        } else {
            data = await apiCall(`/api/test/batch/${batchId}`, 'POST', {model_name: modelName, version: version});
        }
        
        results.push({model: modelName, version: version, result: data});
    }
    
    let html = '<strong>Результаты тестирования:</strong><br>';
    results.forEach(r => {
        if (r.result.error) {
            html += `${r.model} v${r.version}: <span style="color:red">Ошибка - ${r.result.error}</span><br>`;
        } else {
            html += `${r.model} v${r.version}: Точность ${(r.result.accuracy * 100).toFixed(2)}%, размер теста: ${r.result.test_size}<br>`;
        }
    });
    
    resultDiv.className = 'result success';
    resultDiv.innerHTML = html;
}

// Инференс
async function predict() {
    const modelName = document.getElementById('predict-model').value;
    const predictData = document.getElementById('predict-data').value;
    const resultDiv = document.getElementById('predict-result');
    
    if (!modelName || !predictData) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'result error';
        resultDiv.innerHTML = 'Заполните модель и данные';
        return;
    }
    
    resultDiv.style.display = 'block';
    resultDiv.className = 'result';
    resultDiv.innerHTML = 'Выполнение предсказания...';
    
    // Определение формата (CSV или JSON)
    let data;
    if (predictData.trim().startsWith('[') || predictData.trim().startsWith('{')) {
        // JSON
        try {
            const jsonData = JSON.parse(predictData);
            data = {data: jsonData};
        } catch (e) {
            resultDiv.className = 'result error';
            resultDiv.innerHTML = 'Ошибка парсинга JSON';
            return;
        }
    } else {
        // CSV
        data = {csv_data: predictData};
    }
    
    // Получаем версию модели из select
    const modelSelect = document.getElementById('predict-model');
    const selectedOption = modelSelect.options[modelSelect.selectedIndex];
    const modelVersion = selectedOption ? selectedOption.dataset.version : null;
    const versionParam = modelVersion ? `&version=${modelVersion}` : '';
    
    const result = await apiCall(`/api/predict?model_name=${modelName}${versionParam}`, 'POST', data);
    
    if (result.error) {
        resultDiv.className = 'result error';
        resultDiv.innerHTML = `<strong>Ошибка:</strong> ${result.error}`;
    } else {
        resultDiv.className = 'result success';
        resultDiv.innerHTML = `
            <strong>Предсказания:</strong><br>
            <pre>${JSON.stringify(result.predictions, null, 2)}</pre>
        `;
    }
}

// Удаление модели
async function deleteModel(modelName, version) {
    if (!confirm(`Удалить модель ${modelName} версии ${version}?`)) return;
    
    const data = await apiCall(`/api/model/${modelName}/delete?version=${version}`, 'DELETE');
    if (data.error) {
        alert('Ошибка: ' + data.error);
    } else {
        alert('Модель удалена');
        loadModels();
    }
}

// Показать информацию о модели
async function showModelSummary(modelName, version) {
    const data = await apiCall(`/api/model/${modelName}/summary?version=${version}`);
    if (data.error) {
        alert('Ошибка: ' + data.error);
    } else {
        const batchesInfo = data.trained_on_batches && data.trained_on_batches.length > 0 
            ? `Батчи обучения: ${data.trained_on_batches.join(', ')}` 
            : 'Батчи обучения: нет данных';
        alert(`Модель: ${data.model_name} v${data.version}\n` +
              `Тип: ${data.model_type}\n` +
              `Точность: ${data.accuracy ? (data.accuracy * 100).toFixed(2) + '%' : 'N/A'}\n` +
              `Тип обучения: ${data.training_type}\n` +
              `${batchesInfo}\n` +
              `Размер обучающей выборки: ${data.train_size || 'N/A'}\n` +
              `Размер тестовой выборки: ${data.test_size || 'N/A'}\n` +
              `Признаки: ${data.features ? data.features.join(', ') : 'N/A'}\n` +
              `Целевая колонка: ${data.target || 'N/A'}\n` +
              `Создана: ${data.created_at || 'N/A'}`);
    }
}

// Инициализация
document.addEventListener('DOMContentLoaded', function() {
    checkStatus();
    loadModels();
    loadDataStats();
    setInterval(checkStatus, 30000);
    
    // Показать/скрыть поле batch_id при выборе типа теста
    document.getElementById('test-type').addEventListener('change', function() {
        document.getElementById('batch-id-group').style.display = 
            this.value === 'batch' ? 'block' : 'none';
    });
});

