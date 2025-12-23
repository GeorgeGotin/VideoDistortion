# Collector app, dowloading videos, runnings distortions #
import tools_io
import os

from flask import Flask
from flask import request
import json

from pathlib import Path
from werkzeug.exceptions import NotFound

from distortion import distortion_zoo

import runner

import logging
from logging.handlers import RotatingFileHandler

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

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'service': 'collector'})

@app.route("/load", method=['POST'])
def load_video_from_url():
    url_name = request.form['url_name']
    logger.info(f"Looking for URL: {url_name}")
    if url_name in df['video_url']:
        logger.info(f"Archived URL {url_name} found")
        return nice_json({"video_name" : df[df['video_url']==url_name]})
    elif url_name.startswith('/'):
        try:
            logger.info(f"Cpoying URL {url_name}")
            os.sys(f"cp {url_name} {dataset_dir}/{Path(url_name).name}")
            df.loc[len(df)] = {"video_url" : url_name, "video_name" : Path(url_name).stem, "video_path" : f"{dataset_dir}/{Path(url_name).name}"}
            return nice_json({"video_name" : df[df['video_url']==url_name].iloc[0]['video_name']})
            
        except Exception:
            error = f"Error while copying {url_name}"
            logger.error(error)
            return jsonify({'error': error}), 404
    else:
        try:
            logger.info(f"Dowloading URL {url_name}")
            os.sys(f"wget {url_name} {dataset_dir}/{Path(url_name).name}")
            df.loc[len(df)] = {"video_url" : url_name, "video_name" : Path(url_name).stem, "video_path" : f"{dataset_dir}/{Path(url_name).name}"}
            return nice_json({"video_name" : df[df['video_url']==url_name].iloc[0]['video_name']})
            
        except Exception:
            error = f"Error while downloading {url_name}"
            logger.error(error)
            return jsonify({'error': error}), 404

    
@app.route("/list_videos", method=['GET'])
def list_all_videos():
    logger.info(f"All videos listing...")
    return nice_json(df.T.to_dict().values())

        
@app.route("/list_distortions", method=['GET'])
def list_all_distortions():
    logger.info(f"All distortions listing...")
    return nice_json({"distortions" : list(distortion_zoo.keys())})

@app.route("/distortion/<fltr_name>/params_info", method=['GET'])
def distortion_params_info(fltr_name):
    logger.info(f"Getting params_info of {fltr_name}")

    if filter_name not in distortion_zoo.keys():
        error = f"Video {filter_name} not found"
        logger.error(error)
        return jsonify({'error': error}), 404
    params_info = distortion_zoo[filter_name].get_params_info()
    return nice_json(params_info)


@app.route("/run", method=['GET'])
def run_grid():
    logger.info("Running grid")
    if not (video_name := request.args.get('video_name', False)):
        logger.error("No video_name was promouted")
        return "No video_name", 500
    if not (filter_name := request.args.get('filter_name', False)):
        logger.error("No filter_name was promouted")
        return "No filter_name", 500
    if not (params := request.args.get('params', False)):
        logger.error("No params was promouted")
        return "No params", 500
    video_path = df[df['video_name']==video_name].iloc[0]['video_path']

    if os.path.exists(video_path):
        video_stream = np.array(tools_io.y4m_reader(video_path))
    else:
        error = f"Video {video_name} not found"
        logger.error(error)
        return jsonify({'error': error}), 404

    if filter_name not in distortion_zoo.keys():
        error = f"Video {filter_name} not found"
        logger.error(error)
        return jsonify({'error': error}), 404

    try:
        filt = distortion_zoo[filter_name](video_stream.shape, eco=0)
        result = runner.run_params(video_path, filter_name, params)
        return nice_json({'results' : result})

    except Exception as e:
        error = str(e)
        logging.error(f"Got error {error}")
        return jsonify({'error': error}), 500
        



if __name__ == "__main__":
    app.run('0.0.0.0', port=config['ports']['Collector'], debug=True)
