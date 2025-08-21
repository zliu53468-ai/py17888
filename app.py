from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime, timedelta
import random
import os
import joblib

import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, concatenate, Dropout, Attention
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

app = Flask(__name__)
CORS(app)

# 全域變數
ml_model = None
ml_label_encoder = None
MODEL_FILE_MODEL = 'baccarat_ml_model_lstm.h5' 
MODEL_FILE_ENCODER = 'baccarat_ml_label_encoder.joblib'
LOOK_BACK = 6  # 增加時間步長以捕捉更長序列模式

# --- 特徵工程函數 ---
def encode_result_for_ml(result):
    """將 B, P, T 編碼為 One-Hot 格式。"""
    if result == 'B': return [1, 0, 0]
    if result == 'P': return [0, 1, 0]
    if result == 'T': return [0, 0, 1]
    return [0, 0, 0]

def numerical_encode_result(result):
    """將 B, P, T 編碼為數值用於統計計算。"""
    if result == 'B': return 1
    if result == 'P': return -1
    if result == 'T': return 0
    return 0

def calculate_dynamic_window(history_length):
    """根據歷史長度動態計算窗口大小。"""
    return max(5, min(20, int(history_length * 0.1)))

def detect_alternating_pattern(history_slice):
    """偵測交替模式，使用動態窗口。"""
    window = calculate_dynamic_window(len(history_slice))
    if len(history_slice) < window:
        return 0.5
    
    relevant_history = [r for r in history_slice[-window:] if r in ['B', 'P']]
    if len(relevant_history) < 2:
        return 0.5
    
    alternations = 0
    for i in range(len(relevant_history) - 1):
        if relevant_history[i] != relevant_history[i+1]:
            alternations += 1
    return alternations / (len(relevant_history) - 1) if len(relevant_history) > 1 else 0.5

def detect_streak_pattern(history_slice):
    """偵測連勝模式，使用動態窗口。"""
    window = calculate_dynamic_window(len(history_slice))
    if len(history_slice) < 3:
        return 0.5
    
    relevant_slice = history_slice[-window:]
    if not relevant_slice:
        return 0.5

    current_side = relevant_slice[-1]
    if current_side not in ['B', 'P']:
        return 0.5
        
    current_streak = 1
    for i in range(2, len(relevant_slice) + 1):
        if relevant_slice[-i] == current_side:
            current_streak += 1
        else:
            break
    
    return min(1.0, current_streak / float(window))

def get_max_streak_in_window(history_slice, outcome_type):
    """計算特定結果的最大連勝長度，使用動態窗口。"""
    window = calculate_dynamic_window(len(history_slice))
    if not history_slice or window <= 0:
        return 0.0
    
    effective_slice = history_slice[-window:]
    max_s = 0
    current_s = 0
    
    for res in reversed(effective_slice):
        if res == outcome_type:
            current_s += 1
        else:
            max_s = max(max_s, current_s)
            current_s = 0
    max_s = max(max_s, current_s)

    return min(1.0, max_s / float(window))

def get_outcome_ratios(history_slice, outcome_type):
    """計算特定結果的比例。"""
    if not history_slice:
        return 0.0
    count = history_slice.count(outcome_type)
    return count / len(history_slice)

def get_recent_outcome_ratios_features(history):
    """為不同時間窗口生成比例特徵，使用動態窗口。"""
    features = []
    base_window = calculate_dynamic_window(len(history))
    window_sizes = [base_window, base_window*2, base_window*3, 100]
    
    for window in window_sizes:
        current_slice = history[-window:] if len(history) >= window else history[:]
        if not current_slice:
            features.extend([0.33, 0.33, 0.34])
            continue
        
        features.append(get_outcome_ratios(current_slice, 'B'))
        features.append(get_outcome_ratios(current_slice, 'P'))
        features.append(get_outcome_ratios(current_slice, 'T'))
    
    # 加入所有歷史的總比例
    features.append(get_outcome_ratios(history, 'B'))
    features.append(get_outcome_ratios(history, 'P'))
    features.append(get_outcome_ratios(history, 'T'))
    return features

def get_gap_features(history, outcomes=['B', 'P', 'T'], max_gap_value=20):
    """計算距離上一次出現特定結果的局數。"""
    features = []
    for outcome in outcomes:
        gap = 0
        found = False
        for i in range(len(history) - 1, -1, -1):
            if history[i] == outcome:
                found = True
                break
            gap += 1
        features.append(min(gap / float(max_gap_value), 1.0) if found else 1.0)
    return features

def has_pattern_just_broken(history_slice, pattern_type='streak', min_len=3):
    """判斷某種模式是否剛被打破。"""
    if len(history_slice) < min_len + 1:
        return 0.0
    
    last_outcome = history_slice[-1]
    pre_break_sequence = history_slice[-(min_len + 1):-1]

    if pattern_type == 'streak':
        if len(set(pre_break_sequence)) == 1 and pre_break_sequence[0] != last_outcome and pre_break_sequence[0] in ['B', 'P']:
            return 1.0
    elif pattern_type == 'alternation':
        is_alternating = True
        for i in range(len(pre_break_sequence) - 1):
            if pre_break_sequence[i] == pre_break_sequence[i+1]:
                is_alternating = False
                break
        if is_alternating and last_outcome == pre_break_sequence[-1] and last_outcome in ['B', 'P']:
            return 1.0
            
    return 0.0

def get_moving_stats(history_slice, window):
    """計算指定窗口內的移動平均值和標準差。"""
    if len(history_slice) < window:
        return 0.0, 0.0

    numerical_data = [numerical_encode_result(r) for r in history_slice[-window:]]
    arr = np.array(numerical_data)
    
    mean_val = np.mean(arr)
    std_val = np.std(arr)
    return mean_val, std_val

def get_trend_features(history):
    """計算趨勢特徵，包括線性回歸斜率。"""
    if len(history) < 10:
        return [0.0, 0.0]
    
    numerical_data = [numerical_encode_result(r) for r in history[-20:]]  # 使用最近20筆
    x = np.arange(len(numerical_data))
    slope, intercept = np.polyfit(x, numerical_data, 1)
    
    # 計算趨勢強度（R平方）
    y_pred = slope * x + intercept
    ss_res = np.sum((numerical_data - y_pred) ** 2)
    ss_tot = np.sum((numerical_data - np.mean(numerical_data)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    return [slope, r_squared]

def prepare_training_data(history_data, look_back=LOOK_BACK):
    """準備訓練數據。"""
    X_sequence = []
    X_static = []
    y = []
    
    local_label_encoder = LabelEncoder()
    local_label_encoder.fit(['B', 'P', 'T'])

    min_required_history = max(look_back + 1, 50)  # 降低最低要求
    if len(history_data) < min_required_history:
        print(f"訓練歷史數據不足。最低要求: {min_required_history} 筆紀錄。")
        return np.array([]), np.array([]), np.array([]), local_label_encoder

    for i in range(len(history_data) - look_back):
        # 序列特徵
        features_sequence = history_data[i : i + look_back]
        encoded_sequence_step = []
        for res in features_sequence:
            encoded_sequence_step.append(encode_result_for_ml(res))
        X_sequence.append(encoded_sequence_step)
        
        # 靜態特徵
        current_context_for_features = history_data[:i + look_back]
        static_features = []
        
        # 基礎模式特徵
        static_features.append(detect_alternating_pattern(current_context_for_features))
        static_features.append(detect_streak_pattern(current_context_for_features))
        
        # 比例特徵
        recent_ratios_features = get_recent_outcome_ratios_features(current_context_for_features)
        static_features.extend(recent_ratios_features)
        
        # 連勝特徵
        static_features.append(get_max_streak_in_window(current_context_for_features, 'B'))
        static_features.append(get_max_streak_in_window(current_context_for_features, 'P'))
        static_features.append(get_max_streak_in_window(current_context_for_features, 'T'))
        
        # 間隔特徵
        static_features.extend(get_gap_features(current_context_for_features))
        
        # 模式打破特徵
        static_features.append(has_pattern_just_broken(current_context_for_features, 'streak', 3))
        static_features.append(has_pattern_just_broken(current_context_for_features, 'alternation', 4))
        
        # 統計特徵
        mean_10, std_10 = get_moving_stats(current_context_for_features, 10)
        static_features.append(mean_10)
        static_features.append(std_10)
        
        # 趨勢特徵
        trend_features = get_trend_features(current_context_for_features)
        static_features.extend(trend_features)
        
        X_static.append(static_features)
        
        # 標籤
        y.append(local_label_encoder.transform([history_data[i + look_back]])[0])
        
    # 將標籤轉換為 One-Hot 編碼
    num_classes = len(local_label_encoder.classes_)
    y_categorical = to_categorical(y, num_classes=num_classes)
    
    return np.array(X_sequence), np.array(X_static), y_categorical, local_label_encoder

# --- 模型管理 ---
def build_enhanced_model(sequence_input_shape, static_input_shape, num_classes):
    """建立增強型模型，加入注意力機制。"""
    # 序列輸入
    sequence_input = Input(shape=sequence_input_shape, name='sequence_input')
    lstm_layer = LSTM(64, return_sequences=True)(sequence_input)
    
    # 加入注意力機制
    attention = Attention()([lstm_layer, lstm_layer])
    lstm_out = LSTM(32)(attention)
    lstm_out = Dropout(0.3)(lstm_out)

    # 靜態特徵輸入
    static_input = Input(shape=static_input_shape, name='static_input')
    static_dense = Dense(16, activation='relu')(static_input)
    static_dense = Dropout(0.2)(static_dense)

    # 合併特徵
    merged = concatenate([lstm_out, static_dense])
    
    # 輸出層
    dense = Dense(32, activation='relu')(merged)
    dense = Dropout(0.3)(dense)
    output = Dense(num_classes, activation='softmax')(dense)

    model = Model(inputs=[sequence_input, static_input], outputs=output)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train_and_save_model(history_data):
    """訓練並保存模型。"""
    global ml_model, ml_label_encoder
    
    min_required_history = max(LOOK_BACK + 1, 50)
    if len(history_data) < min_required_history:
        return False, f"訓練數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_required_history}。"

    X_sequence_train, X_static_train, y_train_categorical, current_label_encoder = prepare_training_data(history_data, LOOK_BACK)
    
    if len(X_sequence_train) == 0 or len(np.unique(np.argmax(y_train_categorical, axis=1))) < 2:
        return False, "訓練數據不足或不同類別太少，無法有效訓練。"

    # 計算類別權重
    y_labels = np.argmax(y_train_categorical, axis=1)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_labels),
        y=y_labels
    )
    class_weight_dict = dict(enumerate(class_weights))

    # 建立模型
    sequence_input_shape = (LOOK_BACK, X_sequence_train.shape[2])
    static_input_shape = (X_static_train.shape[1],)
    num_classes = y_train_categorical.shape[1]
    model = build_enhanced_model(sequence_input_shape, static_input_shape, num_classes)
    
    try:
        # 訓練模型
        model.fit(
            [X_sequence_train, X_static_train],
            y_train_categorical,
            epochs=30,
            batch_size=32,
            verbose=1,
            class_weight=class_weight_dict,
            validation_split=0.1
        )
    except Exception as e:
        return False, f"模型擬合過程中發生錯誤: {e}"
    
    # 儲存模型
    try:
        model.save(MODEL_FILE_MODEL)
        joblib.dump(current_label_encoder, MODEL_FILE_ENCODER)
        ml_model = model
        ml_label_encoder = current_label_encoder
        return True, "模型已成功訓練。"
    except Exception as e:
        return False, f"儲存模型時發生錯誤: {e}"

def load_ml_model():
    """載入模型。"""
    global ml_model, ml_label_encoder
    try:
        if os.path.exists(MODEL_FILE_MODEL) and os.path.exists(MODEL_FILE_ENCODER):
            ml_model = load_model(MODEL_FILE_MODEL)
            ml_label_encoder = joblib.load(MODEL_FILE_ENCODER)
            print("ML 模型和標籤編碼器已成功載入。")
            return True
        else:
            print("未找到模型檔案，將嘗試使用虛擬數據進行初始訓練。")
            # 生成更真實的虛擬數據
            outcomes = ['B', 'P', 'T']
            dummy_history = []
            for _ in range(100):
                # 模擬真實百家樂的某些模式
                if len(dummy_history) > 10 and random.random() < 0.7:
                    # 70% 機率延續當前模式
                    if dummy_history[-1] in ['B', 'P']:
                        dummy_history.append(dummy_history[-1])
                    else:
                        dummy_history.append(random.choice(['B', 'P']))
                else:
                    # 隨機結果，但和局機率較低
                    if random.random() < 0.1:  # 10% 機率和局
                        dummy_history.append('T')
                    else:
                        dummy_history.append(random.choice(['B', 'P']))
            
            success, message = train_and_save_model(dummy_history)
            if success:
                print("初始模型訓練完成並載入。")
                return True
            else:
                print(f"初始模型訓練失敗: {message}")
                return False
    except Exception as e:
        print(f"載入模型時發生錯誤: {e}")
        return False

# 應用程式啟動時嘗試載入模型
load_ml_model()

# --- 預測邏輯 ---
def predict_next_outcome(history_data):
    """預測下一個結果。"""
    if ml_model is None or ml_label_encoder is None:
        return "模型尚未準備好，請稍候或重試訓練。"

    min_predict_history = max(LOOK_BACK, 50)  # 降低預測最低要求
    if len(history_data) < min_predict_history:
        return f"歷史數據不足 ({len(history_data)} 筆紀錄)。最低要求: {min_predict_history} 筆才能進行預測。"

    try:
        # 準備序列輸入
        features_sequence = history_data[-LOOK_BACK:]
        encoded_sequence_step = []
        for res in features_sequence:
            encoded_sequence_step.append(encode_result_for_ml(res))
        X_sequence_single = np.array([encoded_sequence_step])

        # 準備靜態特徵輸入
        current_context_for_features = history_data[:]
        static_features_single = []
        
        # 基礎模式特徵
        static_features_single.append(detect_alternating_pattern(current_context_for_features))
        static_features_single.append(detect_streak_pattern(current_context_for_features))
        
        # 比例特徵
        recent_ratios_features = get_recent_outcome_ratios_features(current_context_for_features)
        static_features_single.extend(recent_ratios_features)
        
        # 連勝特徵
        static_features_single.append(get_max_streak_in_window(current_context_for_features, 'B'))
        static_features_single.append(get_max_streak_in_window(current_context_for_features, 'P'))
        static_features_single.append(get_max_streak_in_window(current_context_for_features, 'T'))
        
        # 間隔特徵
        static_features_single.extend(get_gap_features(current_context_for_features))
        
        # 模式打破特徵
        static_features_single.append(has_pattern_just_broken(current_context_for_features, 'streak', 3))
        static_features_single.append(has_pattern_just_broken(current_context_for_features, 'alternation', 4))
        
        # 統計特徵
        mean_10, std_10 = get_moving_stats(current_context_for_features, 10)
        static_features_single.append(mean_10)
        static_features_single.append(std_10)
        
        # 趨勢特徵
        trend_features = get_trend_features(current_context_for_features)
        static_features_single.extend(trend_features)

        X_static_single = np.array([static_features_single])

        # 進行預測
        probabilities = ml_model.predict([X_sequence_single, X_static_single])[0]
        predicted_label_index = np.argmax(probabilities)
        predicted_outcome = ml_label_encoder.inverse_transform([predicted_label_index])[0]

        # 獲取每個結果的機率
        outcome_probabilities = {
            ml_label_encoder.inverse_transform([i])[0]: float(probabilities[i])
            for i in range(len(probabilities))
        }

        return {
            "prediction": predicted_outcome,
            "probabilities": outcome_probabilities,
            "confidence": float(probabilities[predicted_label_index])
        }
    except Exception as e:
        return f"預測過程中發生錯誤: {e}"

# --- Flask 路由 ---
@app.route('/')
def home():
    """根路徑，提供API的基本資訊和使用說明"""
    return jsonify({
        "message": "Baccarat Prediction API is running",
        "endpoints": {
            "GET /": "This homepage",
            "GET /status": "Check model status",
            "POST /predict": "Predict next outcome (requires JSON with 'history')",
            "POST /train": "Train model with new data (requires JSON with 'history')",
            "POST /recommendation": "Get betting recommendation (requires JSON with 'history')"
        },
        "usage_example": {
            "predict": {"history": ["B", "P", "B", "T", "P"]}
        }
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    history = data.get('history', [])
    
    history = [h.upper() for h in history]

    if not history:
        return jsonify({"error": "請提供歷史數據。"})

    prediction_result = predict_next_outcome(history)

    if isinstance(prediction_result, str):
        return jsonify({"error": prediction_result}), 400
    
    return jsonify(prediction_result)

@app.route('/train', methods=['POST'])
def train_model_endpoint():
    data = request.json
    history = data.get('history', [])

    history = [h.upper() for h in history]

    if not history:
        return jsonify({"error": "請提供歷史數據。"})

    success, message = train_and_save_model(history)
    if success:
        return jsonify({"message": message}), 200
    else:
        return jsonify({"error": message}), 500

@app.route('/status', methods=['GET'])
def status():
    model_loaded = ml_model is not None and ml_label_encoder is not None
    return jsonify({
        "model_loaded": model_loaded,
        "model_file_exists": os.path.exists(MODEL_FILE_MODEL) and os.path.exists(MODEL_FILE_ENCODER),
        "look_back_length": LOOK_BACK
    })

@app.route('/recommendation', methods=['POST'])
def get_recommendation():
    """提供下注建議，考慮風險和回報。"""
    data = request.json
    history = data.get('history', [])
    
    history = [h.upper() for h in history]
    
    if not history:
        return jsonify({"error": "請提供歷史數據。"})
    
    prediction_result = predict_next_outcome(history)
    
    if isinstance(prediction_result, str):
        return jsonify({"error": prediction_result}), 400
    
    prediction = prediction_result["prediction"]
    probabilities = prediction_result["probabilities"]
    confidence = prediction_result["confidence"]
    
    # 根據信心度提供不同建議
    if confidence < 0.4:
        recommendation = "建議觀望，市場不明確"
        bet_amount = "不下注"
    elif confidence < 0.6:
        recommendation = f"輕度看好 {prediction}，但風險較高"
        bet_amount = "小注"
    elif confidence < 0.8:
        recommendation = f"中度看好 {prediction}"
        bet_amount = "中等注碼"
    else:
        recommendation = f"強烈看好 {prediction}"
        bet_amount = "大注"
    
    return jsonify({
        "prediction": prediction,
        "probabilities": probabilities,
        "confidence": confidence,
        "recommendation": recommendation,
        "bet_amount": bet_amount
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)  # 生產環境關閉 debug