"""
ML Service - платформа обучения и инференса моделей
"""
import os
import yaml
import logging
from logging.handlers import RotatingFileHandler
import pickle
import json
import copy
from flask import Flask, jsonify, request
from datetime import datetime
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
import pandas as pd
import optuna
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

collector_url = config.get("collector_url", "http://collector:5001")
storage_url = config.get("storage_url", "http://storage:5001")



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


MODELS_DIR = config.get('models_dir', '/app/models')
os.makedirs(MODELS_DIR, exist_ok=True)

loaded_models = {}

def get_model_version(model_name):
    version = 1
    while os.path.exists(os.path.join(MODELS_DIR, f"{model_name}_v{version}.pkl")):
        version += 1
    return version

def load_model(model_name, version=None, use_cache=True):
    if version:
        model_key = f"{model_name}_v{version}"
    else:
        version = 1
        while os.path.exists(os.path.join(MODELS_DIR, f"{model_name}_v{version+1}.pkl")):
            version += 1
        model_key = f"{model_name}_v{version}"
    
    if not use_cache or model_key not in loaded_models:
        model_path = os.path.join(MODELS_DIR, f"{model_name}_v{version}.pkl")
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            model = copy.deepcopy(model)
            if use_cache:
                loaded_models[model_key] = model
            logger.info(f"Loaded model: {model_name} v{version} (from file)")
            return model, version
        
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            model = copy.deepcopy(model)
            if use_cache:
                loaded_models[model_name] = model
            logger.info(f"Loaded model: {model_name} (legacy, from file)")
            return model, 1
        
        return None, None
    
    cached_model = loaded_models[model_key]
    model = copy.deepcopy(cached_model)
    logger.info(f"Loaded model: {model_name} v{version} (from cache, copied)")
    return model, version

def save_model(model, model_name, version=None, metadata=None):
    if version is None:
        version = get_model_version(model_name)
    
    model_to_save = copy.deepcopy(model)
    
    model_path = os.path.join(MODELS_DIR, f"{model_name}_v{version}.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(model_to_save, f)
    
    model_key = f"{model_name}_v{version}"
    if model_key in loaded_models:
        del loaded_models[model_key]
    
    if metadata:
        metadata['version'] = version
        metadata['model_name'] = model_name
        metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{version}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    logger.info(f"Saved model: {model_name} v{version} (cache cleared)")
    return version

def create_model(model_type, params=None, use_gridsearch=False, X=None, y=None):
    if model_type == 'logistic_regression':
        if use_gridsearch and X is not None and y is not None:
            param_grid = {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'lbfgs']
            }
            base_model = LogisticRegression(max_iter=1000, random_state=42)
            model = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            model.fit(X, y)
            logger.info(f"GridSearch best params: {model.best_params_}")
        else:
            model = LogisticRegression(**params, max_iter=1000, random_state=42) if params else LogisticRegression(max_iter=1000, random_state=42)
    
    elif model_type == 'knn':
        if use_gridsearch and X is not None and y is not None:
            param_grid = {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            }
            base_model = KNeighborsClassifier()
            model = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            model.fit(X, y)
            logger.info(f"GridSearch best params: {model.best_params_}")
        else:
            model = KNeighborsClassifier(**params) if params else KNeighborsClassifier()
    
    elif model_type == 'boosting' or model_type == 'gradient_boosting':
        if use_gridsearch and X is not None and y is not None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            }
            base_model = GradientBoostingClassifier(random_state=42)
            model = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            model.fit(X, y)
            logger.info(f"GridSearch best params: {model.best_params_}")
        else:
            model = GradientBoostingClassifier(**params, random_state=42) if params else GradientBoostingClassifier(random_state=42)
    
    elif model_type == 'random_forest':
        if use_gridsearch and X is not None and y is not None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }
            base_model = RandomForestClassifier(random_state=42)
            model = GridSearchCV(base_model, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
            model.fit(X, y)
            logger.info(f"GridSearch best params: {model.best_params_}")
        else:
            model = RandomForestClassifier(**params, random_state=42) if params else RandomForestClassifier(n_estimators=100, random_state=42)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'service': 'ml_service'})

@app.route('/train', methods=['POST'])
def train():
    try:
        data = request.get_json()
        if not data or 'video_name' not in data or 'filter_name' not in data:
            return jsonify({'error': 'Missing target field'}), 400
        
        video_name = data['video_name']
        filter_name = data['filter_name']
        
        import requests
        
        response = requests.get(f"{storage_url}/get_all")
        if response.status_code != 200:
            return jsonify({'error': f'Failed to get training data from storage for video {video_name} and {filter_name}'}), 500
        train_data = response.json().get('data', [])

        if not train_data:
            return jsonify({'error': 'No training data available'}), 400
        
        df = pd.DataFrame.from_dict(train_data)
        target_col = data['metric']
        model_name = f"model_{filter_name}_{video_name}"
        model_type = 'random_forest'
        model_params = data.get('model_params', {})
        use_gridsearch = data.get('use_gridsearch', False)
        
        
        if target_col not in df.columns:
            return jsonify({'error': f'Target column {target_col} not found'}), 400
        
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        X = pd.get_dummies(X)
        
        if use_gridsearch:
            model = create_model(model_type, params=None, use_gridsearch=True, X=X, y=y)
        else:
            model = create_model(model_type, params=model_params, use_gridsearch=False)
            model.fit(X, y)
        
       
        version = save_model(model, model_name, metadata={
            'model_name': model_name,
            'model_type': model_type,
            'filter_name' : filter_name,
            'video_name' : video_name,
            'model_params': model_params if not use_gridsearch else (model.best_params_ if hasattr(model, 'best_params_') else {}),
            'use_gridsearch': use_gridsearch,
            'features': list(X.columns),
            'target': target_col,
            'train_size': len(X),
            'test_size': len(X_test) if 'X_test' in locals() else 0,
            'created_at': datetime.now().isoformat(),
            'training_type': 'from_scratch',
        })
        
        logger.info(f"ML_TRAIN | model={model_name} | version={version} | type={model_type} | train_size={len(X)}")
        
        return jsonify({
            'model_name': model_name,
            'version': version,
            'model_type': model_type,
            'train_size': len(X),
            'status': 'success'
        })
    
    except Exception as e:
        logger.error(f"Error training model: {str(e)}")
        return jsonify({'error': str(e)}), 500

def optuna_runner(needed_value, params, calculated_df=pd.DataFrame(), n_trials=100):
    logger.info('Running optuna...')

    df = calculated_df.copy()
    df['type'] = 'calculated'

    def suggester(trial):
        res_params = {}
        for key, value in params_info.items():
            res_params[key] = suggest_type[key](trial, **params_info[key])
        return res_params
    results_params = []
    def func(trial):
        nonlocal results_params
        params = suggester(trial)
        metric_value = df[(df[params.keys()] == params.values()).all(1)][metric_name]
        if metric_value.shape[0] != 0:
            res = distance(metric_value.iloc[0], needed_value)
            if res < threshold:
                trial.study.stop()
            return res
        else:
            results_params.append(params)
            return 0

    df = df.sort_values(metric_name)

    logger.info(f'Looking for {needed_value}...')
    first_gen_right = df[df[metric_name] > needed_value].iloc[  :n_trials//2]
    first_gen_left  = df[df[metric_name] < needed_value].iloc[-n_trials//2: ]
    first_gen = pd.concat([
        first_gen_left,
        first_gen_right
        ])

    params_info = {}
    suggest_type = {}

    for key in params.keys():
        if params[key]['type'] == int:
            min_value = max(first_gen[key].min(), params[key]['range'][0]) if not flag_empty else params[key]['range'][0]
            max_value = min(first_gen[key].max(), params[key]['range'][1]) if not flag_empty else params[key]['range'][1]
            step_value = params[key]['range'][2]
            params_info[key] = {'name':key, 'low':min_value, 'high':max_value, 'step':step_value}
            suggest_type[key] = optuna.Trial.suggest_int
        elif params[key]['type'] == float:
            min_value = max(first_gen[key].min(), params[key]['range'][0]) if not flag_empty else params[key]['range'][0]
            max_value = min(first_gen[key].max(), params[key]['range'][1]) if not flag_empty else params[key]['range'][1]
            step_value = params[key]['range'][2]
            params_info[key] = {'name':key, 'low':min_value, 'high':max_value, 'step':step_value}
            suggest_type[key] = optuna.Trial.suggest_float
        else:
            params_info[key] = {'name':key, 'choices':first_gen[key].unique()}
            suggest_type[key] = optuna.Trial.suggest_categorical

    params_info_df = pd.DataFrame.from_dict(params_info)

    storage = optuna.storages.InMemoryStorage()

    study = optuna.study.create_study(
        sampler=optuna.samplers.QMCSampler(),
        direction='minimize',
        study_name="runner",
        storage=storage,
    )

    for idx, row in first_gen.iterrows():
        params = row[~(row.index == metric_name)].to_dict()
        study.enqueue_trial(params=params, user_attrs=row[metric_name])

    study.optimize(func, n_trials=len(first_gen))
    sampler = optuna.samplers.NSGAIISampler(population_size=50)

    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name="runner",
        storage=storage,
        load_if_exists=True,
    )
    study.optimize(func, n_trials=2*n_trials, n_jobs=1)

    return results_params

@app.route('/prepare', methods=['POST'])
def prepare():
    try:
        data = request.get_json()
        if not data or 'video_name' not in data or 'filter_name' not in data or 'target' not in data or 'generation_size':
            e = 'Missing target field'
            logger.error(e)
            return jsonify({'error': e}), 400
        
        video_name = data['video_name']
        filter_name = data['filter_name']
        generation_size = data.get('generation_size',10)
        target = data.get('target', 10)

        logger.info(f'Trying preparing batch for filter {filter_name} and video {video_name}')
        
        import requests

        response = request.get(f"/distortion/{filter_name}/params_info")
        if response.status_code != 200:
            e = f'Failed to get parameters information from collector for filter {filter_name}'
            logger.error(e)
            return jsonify({'error': e}), 500
        params_info = response.json()
        if not params_info:
            e = f'No parameters information for filter {filter_name} available'
            logger.error(e)
            return jsonify({'error': e}), 400

        
        response = requests.get(f"{storage_url}/get_all", {'video_name':video_name, 'filter_name':filter_name})
        if response.status_code != 200:
            e = f'Failed to get training data from storage for video {video_name} and filter {filter_name}'
            logger.error(e)
            return jsonify({'error': e}), 500
        data = response.json().get('data', [])

        if not data:
            e = 'No training data available'
            logger.error(e)
            return jsonify({'error': e}), 400
        
        df = pd.DataFrame.from_dict(data)
        results_params = optuna_runner(needed_value, params_info, df, generation_size)
        logger.info('Optuna generated batch')
        return jsonify(results_params)
    
    except Exception as e:
        logger.error(f"Error preparing batch: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/model/<model_name>/delete', methods=['DELETE'])
def delete_model(model_name):
    """Удаление модели"""
    try:
        version = request.args.get('version')
        logger.info(f"DELETE_MODEL_REQUEST | model={model_name} | version={version} | args={dict(request.args)}")
        
        deleted_files = []
        deleted_versions = []
        
        if version:
            # Удаление конкретной версии
            try:
                version_int = int(version)
            except ValueError:
                logger.error(f"Invalid version format: {version}")
                return jsonify({'error': f'Invalid version: {version}'}), 400
            
            model_path = os.path.join(MODELS_DIR, f"{model_name}_v{version_int}.pkl")
            metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{version_int}_metadata.json")
            
            logger.info(f"Attempting to delete version {version_int} of model {model_name}")
            logger.info(f"Model path exists: {os.path.exists(model_path)}, Metadata path exists: {os.path.exists(metadata_path)}")
            
            if os.path.exists(model_path):
                try:
                    os.remove(model_path)
                    deleted_files.append(model_path)
                    model_key = f"{model_name}_v{version_int}"
                    if model_key in loaded_models:
                        del loaded_models[model_key]
                    deleted_versions.append(version_int)
                    logger.info(f"Successfully deleted model file: {model_path}")
                except Exception as e:
                    logger.error(f"Error deleting model file {model_path}: {e}")
            else:
                logger.warning(f"Model file not found: {model_path}")
            
            if os.path.exists(metadata_path):
                try:
                    os.remove(metadata_path)
                    deleted_files.append(metadata_path)
                    logger.info(f"Successfully deleted metadata file: {metadata_path}")
                except Exception as e:
                    logger.error(f"Error deleting metadata file {metadata_path}: {e}")
            else:
                logger.warning(f"Metadata file not found: {metadata_path}")
            
            if not deleted_files:
                logger.warning(f"No files found to delete for model {model_name} version {version_int}")
                return jsonify({'error': f'Model {model_name} version {version_int} not found'}), 404
            
            logger.info(f"ML_DELETE_MODEL | model={model_name} | version={version_int} | deleted_versions={deleted_versions} | files={len(deleted_files)}")
            
            return jsonify({
                'model_name': model_name,
                'version': version_int,
                'deleted_versions': deleted_versions,
                'deleted_files': deleted_files,
                'status': 'success'
            })
        else:
            version = 1
            found_any = False
            while True:
                model_path = os.path.join(MODELS_DIR, f"{model_name}_v{version}.pkl")
                metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{version}_metadata.json")
                
                if os.path.exists(model_path) or os.path.exists(metadata_path):
                    found_any = True
                    if os.path.exists(model_path):
                        try:
                            os.remove(model_path)
                            deleted_files.append(model_path)
                            model_key = f"{model_name}_v{version}"
                            if model_key in loaded_models:
                                del loaded_models[model_key]
                            deleted_versions.append(version)
                        except Exception as e:
                            logger.error(f"Error deleting model file {model_path}: {e}")
                    
                    if os.path.exists(metadata_path):
                        try:
                            os.remove(metadata_path)
                            deleted_files.append(metadata_path)
                        except Exception as e:
                            logger.error(f"Error deleting metadata file {metadata_path}: {e}")
                    version += 1
                else:
                    if found_any:
                        version += 1
                        if version > 100:
                            break
                    else:
                        break
            
            legacy_model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
            legacy_metadata_path = os.path.join(MODELS_DIR, f"{model_name}_metadata.json")
            
            if os.path.exists(legacy_model_path):
                try:
                    os.remove(legacy_model_path)
                    deleted_files.append(legacy_model_path)
                    if model_name in loaded_models:
                        del loaded_models[model_name]
                except Exception as e:
                    logger.error(f"Error deleting legacy model file {legacy_model_path}: {e}")
            
            if os.path.exists(legacy_metadata_path):
                try:
                    os.remove(legacy_metadata_path)
                    deleted_files.append(legacy_metadata_path)
                except Exception as e:
                    logger.error(f"Error deleting legacy metadata file {legacy_metadata_path}: {e}")
        
        if not deleted_files:
            return jsonify({'error': 'Model not found'}), 404
        
        logger.info(f"ML_DELETE_MODEL | model={model_name} | version={version} | deleted_versions={deleted_versions} | files={len(deleted_files)}")
        
        return jsonify({
            'model_name': model_name,
            'version': version if version else None,
            'deleted_versions': deleted_versions if not version else [int(version)],
            'deleted_files': deleted_files,
            'status': 'success'
        })
    
    except Exception as e:
        logger.error(f"Error deleting model: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return jsonify({'error': str(e)}), 500

@app.route('/models', methods=['GET'])
def list_models():
    try:
        models_dict = {}
        
        for filename in os.listdir(MODELS_DIR):
            if filename.endswith('_metadata.json'):
                parts = filename.replace('_metadata.json', '').rsplit('_v', 1)
                if len(parts) == 2:
                    model_name, version_str = parts
                    try:
                        version = int(version_str)
                    except:
                        continue
                else:
                    model_name = parts[0]
                    version = 1
                
                with open(os.path.join(MODELS_DIR, filename), 'r') as f:
                    metadata = json.load(f)
                
                if model_name not in models_dict:
                    models_dict[model_name] = []
                
                models_dict[model_name].append({
                    'version': version,
                    **metadata
                })
        
        models_list = []
        for model_name, versions in models_dict.items():
            versions.sort(key=lambda x: x['version'], reverse=True)
            models_list.append({
                'model_name': model_name,
                'latest_version': versions[0]['version'],
                'versions': versions
            })
        
        return jsonify({'models': models_list})
    
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/model/<model_name>/summary', methods=['GET'])
def model_summary(model_name):
    """Описание состояния модели"""
    try:
        version = request.args.get('version')
        
        model, model_version = load_model(model_name, int(version) if version else None)
        if model is None:
            return jsonify({'error': 'Model not found'}), 404
        
        metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{model_version}_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        summary = {
            'model_name': model_name,
            'version': model_version,
            'model_type': metadata.get('model_type', 'unknown'),
            'created_at': metadata.get('created_at'),
            'training_type': metadata.get('training_type', 'unknown'),
            'accuracy': metadata.get('accuracy'),
            'features': metadata.get('features', []),
            'target': metadata.get('target'),
            'train_size': metadata.get('train_size'),
            'test_size': metadata.get('test_size'),
            'model_params': metadata.get('model_params', {}),
            'previous_version': metadata.get('previous_version'),
            'batch_id': metadata.get('batch_id'),
            'trained_on_batches': metadata.get('trained_on_batches', [])
        }
        
        return jsonify(summary)
    
    except Exception as e:
        logger.error(f"Error getting model summary: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/<model_name>', methods=['POST'])
def predict(model_name):
    try:
        version = request.args.get('version')
        
        model, model_version = load_model(model_name, int(version) if version else None)
        if model is None:
            return jsonify({'error': 'Model not found'}), 404
        
        data = request.get_json()
        if not data or 'video_name' not in data or 'filter_name' not in data or 'target' not in data or 'generation_size':
            e = 'Missing target field'
            logger.error(e)
            return jsonify({'error': e}), 400
        
        video_name = data['video_name']
        filter_name = data['filter_name']
        
        if 'csv_data' in data:
            import io
            csv_string = data['csv_data']
            df = pd.read_csv(io.StringIO(csv_string))
        elif 'data' in data:
            if isinstance(data['data'], dict):
                df = pd.DataFrame([data['data']])
            else:
                df = pd.DataFrame(data['data'])
        else:
            return jsonify({'error': 'Missing data or csv_data field'}), 400
        
        metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{model_version}_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            expected_features = metadata.get('features', [])
            if expected_features:
                available_features = [f for f in expected_features if f in df.columns]
                if available_features:
                    X = df[available_features]
                else:
                    X = df.select_dtypes(include=[np.number])
            else:
                X = df.select_dtypes(include=[np.number])
        else:
            X = df.select_dtypes(include=[np.number])
        
        if X.empty:
            return jsonify({'error': 'No numeric columns found'}), 400
        
        X = pd.get_dummies(X)
        predictions = model.predict(X)
        
        result = {
            'predictions': predictions.tolist(),
            'model_name': model_name,
            'version': model_version
        }
        
        
        logger.info(f"ML_PREDICT | model={model_name} | version={model_version} | samples={len(X)}")
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error predicting: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/test/<model_name>', methods=['POST'])
def test(model_name):
    try:
        version = request.args.get('version')
        
        model, model_version = load_model(model_name, int(version) if version else None)
        if model is None:
            return jsonify({'error': 'Model not found'}), 404
        
        data = request.get_json()
        if not data or 'video_name' not in data or 'filter_name' not in data or 'target' not in data or 'generation_size':
            e = 'Missing target field'
            logger.error(e)
            return jsonify({'error': e}), 400
        
        video_name = data['video_name']
        filter_name = data['filter_name']
        
        if 'csv_data' in data:
            import io
            csv_string = data['csv_data']
            df = pd.read_csv(io.StringIO(csv_string))
        elif 'data' in data:
            if isinstance(data['data'], dict):
                df = pd.DataFrame([data['data']])
            else:
                df = pd.DataFrame(data['data'])
        else:
            return jsonify({'error': 'Missing data or csv_data field'}), 400

        
        metadata_path = os.path.join(MODELS_DIR, f"{model_name}_v{model_version}_metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            expected_features = metadata.get('features', [])
            if expected_features:
                available_features = [f for f in expected_features if f in df.columns]
                if available_features:
                    X = df[available_features]
                else:
                    X = df.select_dtypes(include=[np.number])
            else:
                X = df.select_dtypes(include=[np.number])
        else:
            X = df.select_dtypes(include=[np.number])
        
        if X.empty:
            return jsonify({'error': 'No numeric columns found'}), 400

        
        data_with_values = request.get(f'{storage_url}/get_batch', {'video_name':video_name, 'filter_name':filter_name,'params':X.T.to_dict()})
        
        X = pd.get_dummies(X)
        predictions = model.predict(X)
        accuracy = mean_squared_error(data_with_values['metric'], predictions)
        
        result = {
            'true_values' : data_with_values,
            'predictions': predictions.tolist(),
            'model_name': model_name,
            'version': model_version,
            'accuracy' : accuracy,
        }
        
        
        logger.info(f"ML_PREDICT | model={model_name} | version={model_version} | samples={len(X)} | accuracy={accuracy}")
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Error predicting: {str(e)}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = config.get('port', 5003)
    app.run(host='0.0.0.0', port=port, debug=False)

