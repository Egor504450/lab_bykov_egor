import pandas as pd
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
