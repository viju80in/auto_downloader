# app.py

from flask import Flask
from flask import render_template
from flask import request
from flask import jsonify

from AllDevice_SRL import start_pipeline

import threading

app = Flask(__name__)

# =====================================================
# HOME PAGE
# =====================================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================================
# DOWNLOAD PAPERS
# =====================================================

@app.route("/download-papers", methods=["POST"])
def download_papers():

    data = request.get_json()

    topic = data.get("research_topic")

    count = data.get("number_of_papers")

    year = data.get("from_year")

    try:

        result = start_pipeline(

            topic,
            count,
            year
        )

        return jsonify({

            "success": True,

            "message":
            f"Successfully downloaded "
            f"{result['downloaded_pdfs']} papers.",

            "folder":
            result["folder"]

        })

    except Exception as e:

        return jsonify({

            "success": False,

            "message": str(e)

        })

# =====================================================
# RUN SERVER
# =====================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )