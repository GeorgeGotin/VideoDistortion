"""
Storage Service - интерфейс к файловой системе и базе данных
"""
import os
import yaml
import logging
from logging.handlers import RotatingFileHandler
import sqlite3
import json
from flask import Flask, jsonify, request
from datetime import datetime
import pandas as pd
import requests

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

collector_url = config.get("collector_url", "http://collector:5001")

app = Flask(__name__)

@app.route("/", methods=['GET'])
def hello():
    return nice_json({
        "uri": "/",
        "subresource_uris": {
            "collect": "/load",
            "collect": "/list_videos",
            "collect": "/run",
            
        }
    })


def init_db():
    database_path = config.get("database_path", "/app/database.db")
    os.makedirs(os.path.dirname(database_path), exist_ok=True)
    
    conn = sqlite3.connect(database_path)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS videos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_url TEXT NOT NULL,
            video_name TEXT NOT NULL
        )
    ''')

    response = requests.get(f"{collector_url}/list_videos")
    if (response.status_code == 200) and (videos := response.json().get('videos', {})):
        for params in videos.values():
            video_name = params['video_name']
            video_url = params['video_url']

            cursor.execute('''
                        INSERT INTO videos (video_url, video_name)
                        VALUES (?, ?)
                    ''', (
                        video_url,
                        video_name
                    ))
    else:
        logger.warning("No videos found")

    response = requests.get(f"{collector_url}/list_distortions")
    if response.status_code != 200:
        logger.error("Failed to load distortions, found zero")
        conn.commit()
        conn.close()
        return 0
    distortions = response.json().get('distortions', [])
    if not distortions:
        logger.error("Failed to load distortions, found zero")
        conn.commit()
        conn.close()
        return 0

    def create_database(name, params_info):
        create_cmd = f"CREATE TABLE IF NOT EXISTS {name}_results "
        defaults_columns = '''
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_name TEXT NOT NULL,
            metric REAL NOT NULL                    
        '''
        columns = []
        for param, info in params_info.items():
            param_type = 'STR'
            py_type = info['type'] 
            if py_type in [int,'int']:
                param_type = 'INT'
            if py_type in [float,'float']:
                param_type = 'REAL'
            default_value = info['default']
            default_clause = ''
            if default_value is not None:
                if isinstance(default_value, str):
                    default_clause = f" DEFAULT '{default_value}'"
                else:
                    default_clause = f' DEFAULT {default_value}'
            columns.append(f"    {param_name} {sql_type}{not_null}{default_clause}")
            
            param_range = param_config['range']
            if py_type in [str, 'str']:
                allowed_values = [f"'{value}'" for value in param_range]
                check_constraint = f'CHECK ({param} IN ({", ".join(allowed_values)}))'
                check_constraints.append(check_constraint)
            
            elif py_type in [int, float, 'int', 'float']:
                if len(param_range) >= 2:
                    start, stop = param_range[0], param_range[1]
                    
                    if py_type == int:
                        check_constraint = f'CHECK ({param} BETWEEN {start} AND {stop})'
                    else:
                        check_constraint = f'CHECK ({param} BETWEEN {start} AND {stop})'
        create_cmd = f"{create_cmd} (\n {defaults_columns},\n {',\n'.join(columns)} \n) "
        return create_cmd

    
    for dist_name in distortions:
        response = request.get(f"/distortion/{dist_name}/params_info")
        if response.status_code != 200:
            logger.error(f"Failed to load {dist_name} params")
            continue
        params_info = response.json()
        cursor.execute(create_database(dist_name, params_info))

    conn.commit()
    conn.close()
    logger.info("Database initialized")

init_db()

def get_db():
    db_path = config.get("database_path", "/app/database.db")
    return sqlite3.connect(db_path)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'service': 'storage'})

@app.route("/get_batch", method=['GET'])
def get_batch():
    logger.info("Getting batch")
    if not (video_name := request.args.get('video_name', False)):
        logger.error("No video_name was promouted")
        return "No video_name", 500
    if not (filter_name := request.args.get('filter_name', False)):
        logger.error("No filter_name was promouted")
        return "No filter_name", 500
    if not (all_params := request.args.get('params', False)):
        logger.error("No params was promouted")
        return "No params", 500

    comm = get_db()
    cursor = comm.cursor()
    
    cursor.execute("SELECT * FROM videos WHERE video_name = ?", video_name)
    if not cursor.fetchone():
        logger.error(f"No such video {video_name}")
        comm.commit()
        comm.close()
        return f"No such video {video_name}", 500
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", f"{filter_name}_results")
    if not cursor.fetchone():
        logger.error(f"No such filter {filter_name}")
        comm.commit()
        comm.close()
        return f"No such filter {filter_name}", 500

    succ = []
    fail = []

    for params in all_params:
        try:
            cmnd = f"SELECT metric FROM {filter_name}_results WHERE video_name = ?, {','.join(k+' = ?' for k in params.keys())}"
            cursor.execute(cmnd, video_name, *params.values())
            row = cursor.fetchone()
            if row:
                succ.append(params | {'metric' : row[0]}) 
            else:
                fail.append(params)
        except sqlite3.Error as e:
            logger.error(f"SQLITE3 error {str(e)} with {filter_name, video_name, params}")
            fail.append(params)
    
    if fail:
        response = requests.get(f"{collector_url}/run", params={'video_name' : video_name, "filter_name" : filter_name, "params" : fail})
        if response.status_code != 200:
            logger.error("Failed to run new parameters")
        else:
            for params in response.json().get('result', []):
                try:
                    cursor.execute(f'''
                            INSERT INTO videos (video_name, {','.join(params.keys())})
                            VALUES (?, ?, {"?, "*len(params)})
                        ''', (
                            video_name, *params.values()
                        ))
                    succ.append(params)
                except sqlite3.Error as e:
                    logger.error(f"SQLITE3 error {str(e)} with {filter_name, video_name, params}")
    comm.commit()
    comm.close()
    return nice_json({"results" : succ})

@app.route("/get_all", method=['GET'])
def get_all():
    logger.info("Getting all")
    if not (video_name := request.args.get('video_name', False)):
        logger.error("No video_name was promouted")
        return "No video_name", 500
    if not (filter_name := request.args.get('filter_name', False)):
        logger.error("No filter_name was promouted")
        return "No filter_name", 500

    comm = get_db()
    cursor = comm.cursor()
    
    cursor.execute("SELECT * FROM videos WHERE video_name = ?", video_name)
    if not cursor.fetchone():
        logger.error(f"No such video {video_name}")
        comm.commit()
        comm.close()
        return f"No such video {video_name}", 500
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", f"{filter_name}_results")
    if not cursor.fetchone():
        logger.error(f"No such filter {filter_name}")
        comm.commit()
        comm.close()
        return f"No such filter {filter_name}", 500
    
    cursor.execute(f"PRAGMA table_info({filter_name}_results)")
    columns = [row[1] for row in cursor.fetchall()]
    selected_columns = [col for col in columns if col != 'video_name']

    cmnd = f"SELECT {','.join(selected_columns)} FROM {filter_name}_results WHERE video_name = ?"
    cursor.execute(cmnd, video_name)
    succ = cursor.fetchall()


    comm.commit()
    comm.close()
    return nice_json({"results" : succ})


if __name__ == '__main__':
    port = config.get('port', 5002)
    app.run(host='0.0.0.0', port=port, debug=False)

