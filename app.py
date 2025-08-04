from flask import Flask, render_template, request, redirect, url_for, jsonify
import subprocess
import os
from flask_cors import CORS  # ✅ Import Flask-CORS

app = Flask(__name__)
CORS(app)  # ✅ Enable CORS for all routes

# Dictionary to track running Streamlit apps
running_apps = {}

def run_streamlit(script_name, port):
    """ Start a Streamlit app dynamically on a given port. """
    
    # Ensure the script exists
    script_path = os.path.abspath(script_name)
    if not os.path.exists(script_path):
        return {"error": f"Script {script_name} not found at {script_path}"}

    # If the app is already running, return its status
    if port in running_apps:
        return {"status": "already running", "port": port}

    try:
        # Start Streamlit process
        process = subprocess.Popen(
            ["streamlit", "run", script_path, "--server.port", str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        # Store the process reference
        running_apps[port] = process
        return {"status": "started", "port": port}

    except Exception as e:
        return {"error": str(e)}

# Load Q&A from qa.txt
def load_qa():
    qa_list = []
    try:
        with open("qa.txt", "r", encoding="utf-8") as file:
            for line in file:
                if "::" in line:
                    question, answer = line.strip().split("::")
                    qa_list.append({"question": question, "answer": answer})
    except FileNotFoundError:
        return [{"question": "Error", "answer": "qa.txt not found!"}]
    return qa_list

# Route for the home page
@app.route('/')
def index():
    return render_template('index.html')

# Route for the panel page
@app.route('/panel')
def panel():
    return render_template('panel.html')

# Route to start Streamlit dynamically
@app.route('/start_streamlit', methods=['POST'])
def start_streamlit():
    data = request.json
    script_name = data.get("script_name")
    port = data.get("port")

    if not script_name or not port:
        return jsonify({"error": "Missing script_name or port"}), 400

    result = run_streamlit(script_name, port)
    return jsonify(result)

# Route to handle login
@app.route('/login', methods=['POST'])
def login():
    username = request.form.get('username')
    password = request.form.get('password')

    if username == "admin" and password == "password":  # Example check
        return redirect(url_for('panel'))
    else:
        return redirect(url_for('index'))

# Route to get Q&A for Academia
@app.route('/get_academia_qa')
def get_academia_qa():
    return jsonify(load_qa())

if __name__ == '__main__':
    app.run(debug=True)
