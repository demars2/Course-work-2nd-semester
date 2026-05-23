import os
import numpy as np
import librosa
import librosa.display
import parselmouth  # для формантного анализа (обёртка Praat)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib  # для сохранения модели


# ----------------------------------------------------------------------
# 1. Функция извлечения признаков из аудиофайла
# ----------------------------------------------------------------------
def extract_features(file_path):
        # Извлекает акустические признаки из аудиозаписи.
        # Возвращает вектор признаков для одного файла.
    # Загрузка аудио (моно, частота дискретизации 16 кГц)
    y, sr = librosa.load(file_path, sr=16000, mono=True)

    # 1. MFCC (мел-кепстральные коэффициенты) – 13 коэффициентов + средние/дисперсии
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)

    # 2. Спектральные признаки: центроид, спад, плоскостность
    spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]

    # 3. Контраст и хромаграмма (для интонационных особенностей)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # 4. Формантные частоты (через Praat) – важны для оканья/яканья
    #    Используем только устойчивые гласные отрезки (упрощённо – весь сигнал)
    snd = parselmouth.Sound(file_path)
    formant = snd.to_formant_burg(max_number_of_formants=3)
    f1_vals = []
    f2_vals = []
    for t in np.linspace(0, snd.duration, num=50):  # 50 временных срезов
        f1 = formant.get_value_at_time(1, t)
        f2 = formant.get_value_at_time(2, t)
        if not np.isnan(f1) and not np.isnan(f2):
            f1_vals.append(f1)
            f2_vals.append(f2)
    f1_mean = np.mean(f1_vals) if f1_vals else 0
    f2_mean = np.mean(f2_vals) if f2_vals else 0
    f1_std = np.std(f1_vals) if f1_vals else 0
    f2_std = np.std(f2_vals) if f2_vals else 0

    # 5. Энергетические и временны́е характеристики
    rms = librosa.feature.rms(y=y)[0]
    rms_mean = np.mean(rms)
    rms_std = np.std(rms)

    # 6. Частота основного тона (pitch)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[pitches > 0]
    pitch_mean = np.mean(pitch_values) if len(pitch_values) > 0 else 0
    pitch_std = np.std(pitch_values) if len(pitch_values) > 0 else 0

    # Объединяем все признаки в один вектор
    feature_vector = np.hstack([
        mfcc_mean, mfcc_std,
        np.mean(spectral_centroids), np.std(spectral_centroids),
        np.mean(spectral_rolloff), np.std(spectral_rolloff),
        np.mean(zero_crossing_rate), np.std(zero_crossing_rate),
        contrast_mean,
        chroma_mean,
        f1_mean, f2_mean, f1_std, f2_std,
        rms_mean, rms_std,
        pitch_mean, pitch_std
    ])
    return feature_vector


def build_dataset(normal_dir, dialect_dir):

    # Проходит по двум папкам с аудио (нормальный и диалект),
    # извлекает признаки и создаёт матрицу X и метки y.

    X, y = [], []

    # Литературная норма (метка 0)
    for fname in os.listdir(normal_dir):
        if fname.endswith(('.wav', '.mp3', '.ogg')):
            path = os.path.join(normal_dir, fname)
            try:
                feats = extract_features(path)
                X.append(feats)
                y.append(0)
            except Exception as e:
                print(f"Ошибка обработки {path}: {e}")

    # Диалекты (метка 1)
    for fname in os.listdir(dialect_dir):
        if fname.endswith(('.wav', '.mp3', '.ogg')):
            path = os.path.join(dialect_dir, fname)
            try:
                feats = extract_features(path)
                X.append(feats)
                y.append(1)
            except Exception as e:
                print(f"Ошибка обработки {path}: {e}")

    return np.array(X), np.array(y)

def train_model(X, y):
    # Разделение на обучение/тест
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Масштабирование признаков
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Выбор классификатора (SVM с RBF-ядром)
    clf = SVC(kernel='rbf', C=10, gamma=0.01, probability=True)
    clf.fit(X_train_scaled, y_train)

    # Оценка
    y_pred = clf.predict(X_test_scaled)
    print("Точность на тесте:", accuracy_score(y_test, y_pred))
    print("\nОтчёт классификации:")
    print(classification_report(y_test, y_pred, target_names=['литературная норма', 'диалект']))

    # Сохраняем модель и scaler для дальнейшего использования
    joblib.dump(clf, 'dialect_classifier.pkl')
    joblib.dump(scaler, 'scaler.pkl')

    return clf, scaler


def predict_new_audio(file_path, model_path='dialect_classifier.pkl', scaler_path='scaler.pkl'):
    # Загружает обученную модель и выдаёт предсказание для одного файла.
    clf = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    feats = extract_features(file_path).reshape(1, -1)
    feats_scaled = scaler.transform(feats)

    proba = clf.predict_proba(feats_scaled)[0]
    pred_class = clf.predict(feats_scaled)[0]

    label = 'литературная норма' if pred_class == 0 else 'диалект'
    print(f"\nАнализ файла: {file_path}")
    print(f"Результат: {label}")
    print(f"Уверенность: {proba[pred_class] * 100:.2f}%")
    return label, proba


if __name__ == "__main__":
    normal_path = "/Users/pavelzarkov/Documents/курсач/praat/Литературный"
    dialect_path = "/Users/pavelzarkov/Documents/курсач/praat/Диалект"
    X, y = build_dataset(normal_path, dialect_path)

    model, scaler = train_model(X, y)

    predict_new_audio(input("Введите папку, где, и файл "))#/Users/pavelzarkov/Documents/курсач/praat/тест/Д8938_Сельцо-1641399-1645399.wav