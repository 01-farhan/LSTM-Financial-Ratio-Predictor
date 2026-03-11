import os, io, base64, warnings, threading
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from werkzeug.utils import secure_filename

warnings.filterwarnings("ignore")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    tf.get_logger().setLevel("ERROR")
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

ALLOWED = {"csv"}
results_store = {}   


#helpers

def allowed_file(fname):
    return "." in fname and fname.rsplit(".", 1)[1].lower() in ALLOWED


def clean_val(v):
    if pd.isna(v): return np.nan
    if isinstance(v, (int, float)): return float(v)
    s = str(v).strip().replace(",", "")
    if "%" in s:
        try: return float(s.replace("%", "").strip()) / 100
        except: return np.nan
    try: return float(s)
    except: return np.nan


def load_csv(path):
    raw = pd.read_csv(path, skipinitialspace=True)
    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    first_val = str(raw.iloc[0, 0]).strip()
    is_year = any(k in first_val for k in
                  ["Mar","Jun","Sep","Dec","FY","Q1","Q2","Q3","Q4","20","19","18"])
    if is_year:
        raw = raw.set_index(raw.columns[0])
    else:
        raw = raw.set_index(raw.columns[0]).T
    raw.index.name = "Year"
    for col in raw.columns:
        raw[col] = raw[col].apply(clean_val)
    raw = raw.dropna(axis=1, how="all").fillna(raw.mean())
    raw = raw.sort_index().reset_index(drop=True)
    return raw


def make_sequences(scaled, look_back):
    X, y = [], []
    for i in range(len(scaled) - look_back):
        X.append(scaled[i:i+look_back])
        y.append(scaled[i+look_back])
    return np.array(X), np.array(y)


def build_model(look_back, n_feat):
    model = Sequential([
        LSTM(32, activation="tanh", input_shape=(look_back, n_feat),
             recurrent_dropout=0.1),
        Dropout(0.2),
        Dense(n_feat)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def mc_predict(model, X_input, n=200, ci=90):
    preds = np.array([model(X_input, training=True).numpy() for _ in range(n)])
    preds = preds[:, 0, :]
    alpha = (100 - ci) / 2
    return preds.mean(0), np.percentile(preds, alpha, axis=0), np.percentile(preds, 100-alpha, axis=0)


def safe_mape(a, p):
    mask = np.abs(a) > 1e-8
    if mask.sum() == 0: return np.nan
    return mean_absolute_percentage_error(a[mask], p[mask]) * 100


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def make_charts(df, y_te_actual, y_pr_actual,
                pred_mean, pred_lo, pred_hi,
                train_size, look_back, next_label, ci_pct):
    charts = {}
    ratios  = list(df.columns)
    n_feat  = len(ratios)
    BG      = "#080f1a"
    PANEL   = "#0d1b2a"
    BLUE    = "#38bdf8"
    ORANGE  = "#fb923c"
    GREEN   = "#4ade80"
    GRID    = "#1e3a5f"

    #Chart 1: Actual vs Predicted 
    cols = min(3, n_feat)
    rows = (n_feat + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 3.5*rows),
                             facecolor=BG)
    fig.suptitle("Actual vs Predicted — Test Window",
                 color="white", fontsize=13, fontweight="bold", y=1.01)
    axes = np.array(axes).flatten()
    test_start = train_size + look_back

    for i, ratio in enumerate(ratios):
        ax = axes[i]
        ax.set_facecolor(PANEL)
        ax.plot(df[ratio].values, color=BLUE, lw=1.8, label="Actual")
        if len(y_te_actual):
            xs = list(range(test_start, test_start + len(y_te_actual)))
            ax.plot(xs, y_pr_actual[:, i], color=ORANGE,
                    lw=1.5, ls="--", label="Predicted")
        ax.set_title(ratio, color="#cbd5e1", fontsize=8, pad=4)
        ax.tick_params(colors="#64748b", labelsize=6)
        ax.grid(color=GRID, lw=0.4)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.legend(fontsize=6, facecolor=PANEL, labelcolor="white",
                  framealpha=0.7, loc="upper left")

    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    plt.tight_layout()
    charts["actual_vs_pred"] = fig_to_b64(fig)
    plt.close(fig)

    #Chart 2: Forecast with CI 
    n_show = min(12, n_feat)
    cols2  = min(3, n_show)
    rows2  = (n_show + cols2 - 1) // cols2
    fig2, axes2 = plt.subplots(rows2, cols2,
                               figsize=(6*cols2, 3.5*rows2), facecolor=BG)
    fig2.suptitle(f"Forecast: {next_label}  ({int(ci_pct)}% Confidence Interval)",
                  color="white", fontsize=13, fontweight="bold", y=1.01)
    axes2 = np.array(axes2).flatten()

    for i in range(n_show):
        ratio = ratios[i]
        ax    = axes2[i]
        ax.set_facecolor(PANEL)
        hist = df[ratio].values
        ax.plot(range(len(hist)), hist, color=BLUE, lw=1.8, label="Historical")
        xn = len(hist)
        ax.scatter([xn], [pred_mean[i]], color=GREEN, s=70, zorder=6,
                   label="Forecast")
        ax.vlines(xn, pred_lo[i], pred_hi[i],
                  color=GREEN, lw=3, alpha=0.5)
        ax.fill_between([xn-0.4, xn+0.4], pred_lo[i], pred_hi[i],
                        color=GREEN, alpha=0.15)
        ax.set_title(ratio, color="#cbd5e1", fontsize=8, pad=4)
        ax.set_xticks([xn])
        ax.set_xticklabels([next_label], color="#64748b", fontsize=6)
        ax.tick_params(colors="#64748b", labelsize=6)
        ax.grid(color=GRID, lw=0.4)
        for sp in ax.spines.values(): sp.set_edgecolor(GRID)
        ax.legend(fontsize=6, facecolor=PANEL, labelcolor="white",
                  framealpha=0.7, loc="upper left")

    for j in range(n_show, len(axes2)): axes2[j].set_visible(False)
    plt.tight_layout()
    charts["forecast"] = fig_to_b64(fig2)
    plt.close(fig2)

    return charts


def run_lstm(path, look_back=3, epochs=300, mc_samples=200,
             ci_pct=90, next_label="Mar '26"):
    df      = load_csv(path)
    n, nf   = df.shape
    train_e = int(n * 0.8)
    scaler  = MinMaxScaler(feature_range=(0.05, 0.95))
    scaler.fit(df.iloc[:train_e].values)
    scaled  = scaler.transform(df.values)

    X, y       = make_sequences(scaled, look_back)
    ts         = max(1, int(len(X) * 0.8))
    X_tr, X_te = X[:ts], X[ts:]
    y_tr, y_te = y[:ts], y[ts:]

    model = build_model(look_back, nf)
    cbs   = [
        EarlyStopping(monitor="val_loss" if len(X_te) else "loss",
                      patience=30, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss" if len(X_te) else "loss",
                          factor=0.5, patience=15, verbose=0)
    ]
    model.fit(X_tr, y_tr, epochs=epochs, batch_size=1,
              validation_data=(X_te, y_te) if len(X_te) else None,
              callbacks=cbs, verbose=0)

    metrics = {}
    y_te_actual = y_pr_actual = np.array([]).reshape(0, nf)
    if len(X_te):
        yp_sc        = model.predict(X_te, verbose=0)
        y_te_actual  = scaler.inverse_transform(y_te)
        y_pr_actual  = scaler.inverse_transform(yp_sc)
        mse  = mean_squared_error(y_te_actual, y_pr_actual)
        rmse = float(np.sqrt(mse))
        mape = float(safe_mape(y_te_actual, y_pr_actual))
        metrics = dict(mse=round(float(mse),6), rmse=round(rmse,4),
                       mape=round(mape,2))

    last_seq   = scaled[-look_back:].reshape(1, look_back, nf)
    mn, lo, hi = mc_predict(model, last_seq, mc_samples, ci_pct)
    pred_mean  = scaler.inverse_transform(mn.reshape(1,-1))[0]
    pred_lo    = scaler.inverse_transform(lo.reshape(1,-1))[0]
    pred_hi    = scaler.inverse_transform(hi.reshape(1,-1))[0]

    pred_rows = [
        {"ratio": r,
         "predicted": round(float(pred_mean[i]), 4),
         "lower":     round(float(pred_lo[i]),   4),
         "upper":     round(float(pred_hi[i]),   4)}
        for i, r in enumerate(df.columns)
    ]

    charts = make_charts(df, y_te_actual, y_pr_actual,
                         pred_mean, pred_lo, pred_hi,
                         ts, look_back, next_label, ci_pct)

    return dict(
        company=os.path.splitext(os.path.basename(path))[0],
        n_years=n, n_ratios=nf,
        metrics=metrics,
        predictions=pred_rows,
        next_label=next_label,
        ci_pct=int(ci_pct),
        charts=charts
    )


# routes 

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not TF_AVAILABLE:
        return jsonify({"error": "TensorFlow not installed. Run: pip install tensorflow"}), 500

    files      = request.files.getlist("files")
    look_back  = int(request.form.get("look_back", 3))
    epochs     = int(request.form.get("epochs", 300))
    next_label = request.form.get("next_label", "Mar '26").strip()
    ci_pct     = float(request.form.get("ci_pct", 90))

    if not files or files[0].filename == "":
        return jsonify({"error": "No files uploaded"}), 400

    all_results = []
    for f in files:
        if not allowed_file(f.filename):
            continue
        fname = secure_filename(f.filename)
        path  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
        f.save(path)
        try:
            res = run_lstm(path, look_back, epochs, 200, ci_pct, next_label)
            all_results.append(res)
        except Exception as e:
            all_results.append({"error": str(e),
                                 "company": fname})

    return jsonify({"results": all_results})


@app.route("/download/<company>/<label>")
def download(company, label):
    key = f"{company}_{label}"
    if key not in results_store:
        return "Not found", 404
    df  = pd.DataFrame(results_store[key])
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        io.BytesIO(buf.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"{company}_forecast_{label}.csv"
    )


if __name__ == "__main__":
    os.makedirs("static/uploads", exist_ok=True)
    app.run(debug=True, port=5000)
