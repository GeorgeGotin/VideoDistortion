"""
Visualization Service - интерактивный GUI
"""
import os
import yaml
import logging
import requests
from flask import Flask, render_template, jsonify, request, send_file
import json
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def nice_json(arg):
    response = make_response(json.dumps(arg, sort_keys = True, indent=4))
    response.headers['Content-type'] = "application/json"
    return response

def load_config():
    try:
        with open(f"local_config.json", "r") as f:
            config = json.load(f)
            logger.info("local config got")
        msg = "Configuration fiel from local_config.json loaded."
    except FileNotFoundError:
        config = {}
        msg = "Configuration file not found, all configuration parameters will be hardcoded from now."
    return config, msg

config, config_msg = load_config()


logging.basicConfig()
logger = logging.getLogger(__name__)

def logging():
    log_dir = config.get('log_dir', "./logs/collector.log")
    log_file = config.get('log_file', "./logs/collector.log")
    os.makedirs(log_dir, exist_ok=True)
    log_path = log_dir + log_file

    handler = RotatingFileHandler(log_path, maxBytes=5*1024*1024, backupCount=5)
    handler.setLevel(logging.INFO)
    handler.setFormatter( logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s') )

    logger.addHandler(handler)
    return log_path

logger.info(f'Logging initialized in {logging()}')
logger.info(f"Config was loaded earlier with message: {config_msg}")


app = Flask(__name__)

WEB_MASTER_URL = config.get('web_master_url', 'http://web_master:5004')

def call_api(endpoint, method='GET', data=None):
    try:
        url = f"{WEB_MASTER_URL}{endpoint}"
        if method == 'GET':
            response = requests.get(url, timeout=10)
        elif method == 'POST':
            response = requests.post(url, json=data, timeout=30)
        elif method == 'DELETE':
            response = requests.delete(url, timeout=10)
        else:
            return None
        
        return response.json() if response.status_code == 200 else None
    except Exception as e:
        logger.error(f"Error calling API: {str(e)}")
        return None

@app.route('/')
def index():
    return render_template('index_new.html')

@app.route('/health', methods=['GET'])
def health_direct():
    return jsonify({'status': 'healthy', 'service': 'visualization'})

@app.route('/api/health', methods=['GET'])
def health():
    status = call_api('/health')
    return jsonify(status or {'status': 'error'})

@app.route('/api/load', methods=['POST'])
def collect():
    data = request.get_json()
    result = call_api('/collector/load', 'POST', data)
    return jsonify(result or {'error': 'Failed to load video'})

@app.route('/api/prepare_batch', methods=['POST'])
def prepare_batch():
    data = request.get_json()
    result = call_api('/ml/prepare', 'POST', data)
    return jsonify(result or {'error': 'Failed to prepare batch'})

@app.route('/api/predict_on_batch/<model_name>', methods=['POST'])
def prepare_batch(model_name):
    data = request.get_json()
    result = call_api(f'/ml/predict/{model_name}', 'POST', data)
    return jsonify(result or {'error': 'Failed to predict on batch'})

@app.route('/api/test_on_batch/<model_name>', methods=['POST'])
def prepare_batch(model_name):
    data = request.get_json()
    result = call_api(f'/ml/test/{model_name}', 'POST', data)
    return jsonify(result or {'error': 'Failed to test on batch'})

@app.route('/api/train', methods=['POST'])
def train():
    data = request.get_json()
    result = call_api('/ml/train', 'POST', data)
    return jsonify(result or {'error': 'Failed to train model'})

@app.route('/api/predict', methods=['POST'])
def predict():
    """Предсказание"""
    data = request.get_json()
    model_name = request.args.get('model_name')
    version = request.args.get('version')
    if not model_name:
        return jsonify({'error': 'model_name is required'}), 400
    
    endpoint = f'/ml/predict/{model_name}'
    if version:
        endpoint += f'?version={version}'
    
    result = call_api(endpoint, 'POST', data)
    return jsonify(result or {'error': 'Failed to predict'})

@app.route('/api/models', methods=['GET'])
def list_models():
    result = call_api('/ml/models')
    return jsonify(result or {'models': []})

@app.route('/api/videos', methods=['GET'])
def list_videos():
    result = call_api('/collector/list_videos')
    return jsonify(result or {})

@app.route('/api/distortions', methods=['GET'])
def list_distortions():
    result = call_api('/collector/list_distortions')
    return jsonify(result or [])

@app.route('/api/model/<model_name>/summary', methods=['GET'])
def model_summary(model_name):
    version = request.args.get('version')
    endpoint = f'/ml/model/{model_name}/summary'
    if version:
        endpoint += f'?version={version}'
    result = call_api(endpoint)
    return jsonify(result or {'error': 'Failed to get model summary'})

@app.route('/api/model/<model_name>/delete', methods=['DELETE'])
def delete_model(model_name):
    version = request.args.get('version')
    endpoint = f'/ml/model/{model_name}/delete'
    if version:
        endpoint += f'?version={version}'
    result = call_api(endpoint, 'DELETE')
    return jsonify(result or {'error': 'Failed to delete model'})

@app.route('/api/report/<model_name>', methods=['GET'])
def generate_report(model_name):
    """Сценарий 4: Генерация отчета о модели"""
    try:
        models_result = call_api('/ml/models')
        if not models_result or 'models' not in models_result:
            return jsonify({'error': 'Failed to get models'}), 500
        
        model_info = None
        for m in models_result['models']:
            if m.get('model_name') == model_name:
                model_info = m
                break
        
        if not model_info:
            return jsonify({'error': 'Model not found'}), 404
        
        html_report = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Report: {model_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #333; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                .metric {{ font-weight: bold; color: #2196F3; }}
            </style>
        </head>
        <body>
            <h1>Model Report: {model_name}</h1>
            <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            
            <h2>Model Metrics</h2>
            <table>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                </tr>
                <tr>
                    <td>Accuracy</td>
                    <td class="metric">{model_info.get('accuracy', 'N/A')}</td>
                </tr>
                <tr>
                    <td>Target Column</td>
                    <td>{model_info.get('target', 'N/A')}</td>
                </tr>
                <tr>
                    <td>Train Size</td>
                    <td>{model_info.get('train_size', 'N/A')}</td>
                </tr>
                <tr>
                    <td>Test Size</td>
                    <td>{model_info.get('test_size', 'N/A')}</td>
                </tr>
                <tr>
                    <td>Created At</td>
                    <td>{model_info.get('created_at', 'N/A')}</td>
                </tr>
            </table>
            
            <h2>Features</h2>
            <ul>
                {''.join([f'<li>{feature}</li>' for feature in model_info.get('features', [])])}
            </ul>
        </body>
        </html>
        """
        
        report_path = f"/tmp/report_{model_name}.html"
        with open(report_path, 'w') as f:
            f.write(html_report)
        
        return send_file(report_path, mimetype='text/html', as_attachment=True, 
                        download_name=f'report_{model_name}.html')
    
    except Exception as e:
        logger.error(f"Error generating report: {str(e)}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = config.get('port', 5005)
    app.run(host='0.0.0.0', port=port, debug=False)

