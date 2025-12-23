import os
import yaml
import logging
import requests
import time
from flask import Flask, jsonify, request
from flask_cors import CORS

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

SERVICES = {
    'collector': config.get('collector_url', 'http://collector:5001'),
    'storage': config.get('storage_url', 'http://storage:5002'),
    'ml_service': config.get('ml_service_url', 'http://ml_service:5003'),
    'visualization': config.get('visualization_url', 'http://visualization:5005')
}

def proxy_request(service_name, endpoint, method='GET', data=None, retries=3):
    base_url = SERVICES.get(service_name)
    if not base_url:
        return None, {'error': f'Service {service_name} not found'}
    
    url = f"{base_url}{endpoint}"
    
    for attempt in range(retries):
        try:
            if method == 'GET':
                response = requests.get(url, timeout=10)
            elif method == 'POST':
                response = requests.post(url, json=data, timeout=30)
            elif method == 'DELETE':
                response = requests.delete(url, timeout=10)
            else:
                return None, {'error': f'Method {method} not supported'}
            
            return response.status_code, response.json()
        
        except requests.exceptions.RequestException as e:
            if attempt < retries - 1:
                wait_time = 2 ** attempt
                logger.warning(f"Error proxying to {service_name} (attempt {attempt + 1}/{retries}): {str(e)}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error(f"Error proxying to {service_name} after {retries} attempts: {str(e)}")
                return 500, {'error': f'Service {service_name} unavailable: {str(e)}'}
    
    return 500, {'error': f'Service {service_name} unavailable'}

@app.route('/health', methods=['GET'])
def health():
    services_status = {}
    
    for service_name in SERVICES:
        status_code, response = proxy_request(service_name, '/health')
        services_status[service_name] = {
            'status': 'healthy' if status_code == 200 else 'unhealthy',
            'response': response
        }
    
    all_healthy = all(s['status'] == 'healthy' for s in services_status.values())
    
    return jsonify({
        'status': 'healthy' if all_healthy else 'degraded',
        'services': services_status
    })

@app.route('/collector/<path:endpoint>', methods=['GET', 'POST', 'DELETE'])
def collector_proxy(endpoint):
    method = request.method
    data = request.get_json() if method == 'POST' else None
    
    query_string = request.query_string.decode('utf-8')
    full_endpoint = f'/{endpoint}'
    if query_string:
        full_endpoint += f'?{query_string}'
    
    status_code, response = proxy_request('collector', full_endpoint, method, data)
    return jsonify(response), status_code

@app.route('/storage/<path:endpoint>', methods=['GET', 'POST'])
def storage_proxy(endpoint):
    method = request.method
    data = request.get_json() if method == 'POST' else None
    status_code, response = proxy_request('storage', f'/{endpoint}', method, data)
    return jsonify(response), status_code

@app.route('/ml/<path:endpoint>', methods=['GET', 'POST', 'DELETE'])
def ml_proxy(endpoint):
    method = request.method
    data = request.get_json() if method == 'POST' else None
    
    query_string = request.query_string.decode('utf-8')
    full_endpoint = f'/{endpoint}'
    if query_string:
        full_endpoint += f'?{query_string}'
    
    logger.info(f"ML_PROXY | method={method} | endpoint={full_endpoint} | query_string={query_string}")
    
    status_code, response = proxy_request('ml_service', full_endpoint, method, data)
    return jsonify(response), status_code

@app.route('/status', methods=['GET'])
def status():
    return jsonify({
        'system': 'mlops_micro',
        'services': list(SERVICES.keys()),
        'gateway_port': config.get('port', 5004)
    })

if __name__ == '__main__':
    logger.info("Waiting 5 seconds for other services to start...")
    time.sleep(5)
    
    port = config.get('port', 5004)
    logger.info(f"Starting Web Master on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)

