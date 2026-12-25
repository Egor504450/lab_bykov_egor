import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

INPUT_FILE = 'hakhathon_data.xlsx'
OUTPUT_FILE = 'result.csv'
N_CLASSES = 9
FEATURE_WINDOW = 60
SMOOTH_WINDOW = 301
RANDOM_STATE = 42

SENSOR_COLUMNS = ['Depth', 'HL', 'TravelingBlockPosition', 'ManifoldPressure', 'ROP',
                  'InletFlow', 'Load', 'BitPosition', 'WedgePosition', 'Turn_rotor']


def load_data(path):
    data = pd.read_excel(path)
    print('Загружено строк:', len(data))
    return data


def clean_data(data):
    for column in SENSOR_COLUMNS:
        text = data[column].astype(str).str.replace(',', '.')
        data[column] = pd.to_numeric(text, errors='coerce')

    print('Пропусков до заполнения:', int(data[SENSOR_COLUMNS].isna().sum().sum()))

    data[SENSOR_COLUMNS] = data[SENSOR_COLUMNS].interpolate().bfill()

    print('Пропусков после заполнения:', int(data[SENSOR_COLUMNS].isna().sum().sum()))
    return data


def make_features(data):
    used_columns = [c for c in SENSOR_COLUMNS if c != 'Depth']

    features = pd.DataFrame(index=data.index)
    for column in used_columns:
        window = data[column].rolling(FEATURE_WINDOW, center=True, min_periods=1)
        features[column + '_mean'] = window.mean()
        features[column + '_std'] = window.std().fillna(0)

    print('Количество признаков:', features.shape[1])
    return features


def cluster(features):
    scaled = StandardScaler().fit_transform(features)

    model = KMeans(n_clusters=N_CLASSES, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(scaled)
    return labels


def smooth_labels(labels):
    half = SMOOTH_WINDOW // 2
    n = len(labels)
    smoothed = np.zeros(n, dtype=int)

    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        counts = np.bincount(labels[start:end], minlength=N_CLASSES)
        smoothed[i] = counts.argmax()

    return smoothed


def save_result(data, labels):
    result = pd.DataFrame({'ID': data['ID'], 'class': labels})

    assert len(result) == len(data)
    assert result['ID'].is_unique
    assert result['class'].nunique() == N_CLASSES
    assert result['class'].isna().sum() == 0

    result.to_csv(OUTPUT_FILE, index=False)
    print('Сохранено в', OUTPUT_FILE)
    print('Размеры классов:', result['class'].value_counts().sort_index().tolist())


if __name__ == '__main__':
    df = load_data(INPUT_FILE)
    df = clean_data(df)
    feats = make_features(df)
    raw_labels = cluster(feats)
    print('Смен класса до сглаживания:', int((np.diff(raw_labels) != 0).sum()))
    final_labels = smooth_labels(raw_labels)
    print('Смен класса после сглаживания:', int((np.diff(final_labels) != 0).sum()))
    save_result(df, final_labels)import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_excel('hakhathon_data.xlsx')
cols = ['Depth', 'HL', 'TravelingBlockPosition', 'ManifoldPressure', 'ROP',
        'InletFlow', 'Load', 'BitPosition', 'WedgePosition', 'Turn_rotor']

for c in cols:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors='coerce')
df[cols] = df[cols].interpolate().bfill()


use = [c for c in cols if c != 'Depth']
window = 60
feats = pd.DataFrame(index=df.index)
for c in use:
    roll = df[c].rolling(window, center=True, min_periods=1)
    feats[c + '_mean'] = roll.mean()
    feats[c + '_std'] = roll.std().fillna(0)

X = StandardScaler().fit_transform(feats)
labels = KMeans(n_clusters=9, n_init=10, random_state=42).fit_predict(X)


onehot = pd.get_dummies(labels).astype(float)
smooth = onehot.rolling(301, center=True, min_periods=1).mean().values.argmax(axis=1)

pd.DataFrame({'ID': df['ID'], 'class': smooth}).to_csv('submission_simple.csv', index=False)
print(np.bincount(smooth))
