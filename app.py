from flask import Flask, request, jsonify, render_template
from utils.analyzer import analyze_text_input, analyze_url_input  
app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze_text", methods=["POST"])
def analyze_text():
    data = request.get_json()
    input_text = data.get("text", "")
    result = analyze_text_input(input_text)
    return jsonify(result)

@app.route("/analyze_url", methods=["POST"])
def analyze_url():
    data = request.get_json()
    url = data.get("url", "")
    result = analyze_url_input(url)
    return jsonify(result)
@app.route("/video_result")
def video_result_page():
    return render_template("video_result.html")


if __name__ == "__main__":
    app.run(debug=True)
