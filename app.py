import pickle
from flask import Flask, request, render_template
crop_pred_model = pickle.load(open("crop_predictor_model.pkl", "rb"))
app = Flask(__name__)
@app.route("/",methods=["GET", "POST"])
def predict_crop():
    if request.method == "GET":
        return render_template("user_input.html")
    elif request.method == "POST":
        N = request.form["N"]
        P = request. form ["P"]
        K = request.form ["K"]
        temprature = request. form["temperature"]
        humidity = request.form["humidity"]
        ph = request. form ["ph"]
        rainfall = request.form["rainfall"]
        pred_crop_arr = crop_pred_model.predict([[N,P,K, temprature, humidity,ph, rainfall]])
        pred_crop = pred_crop_arr[0]
        return render_template( "result.html", pred_crop=pred_crop)
if __name__ == "__main__":
    app. run (debug=True)