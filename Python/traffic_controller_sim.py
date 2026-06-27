# traffic_controller_sim.py
from flask import Flask, request, jsonify
import time

app = Flask(__name__)

@app.route('/priority', methods=['POST'])
def priority():
    data = request.json or {}
    print("PRIORITY REQUEST RECEIVED:", data, " at ", time.ctime())
    # simulate override (here you would control hardware / PLC / microcontroller)
    return jsonify({"status": "ok", "received": data}), 200

if __name__ == "__main__":
    app.run(port=5000)
